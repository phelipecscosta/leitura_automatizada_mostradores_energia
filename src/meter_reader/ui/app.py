"""Janela nativa da interface (E12; D1′; ET8, T8.1 e T8.4b).

A janela da pywebview (WebView2 no Windows) exibe o index.html e expõe a classe Api
ao JavaScript (window.pywebview.api). O motor roda no mesmo processo (D1′), pelo
serviço (meter_reader.service), sem servidor nem porta local.

"Analisar fotos" segue o roteiro da spec 2.4, ações 3 a 7: pasta das fotos ->
BaseExtracao (validado na hora) -> Parâmetros (opcional) -> lote já processado ->
processamento em segundo plano, com progresso e cancelamento -> feedback.

Uso em desenvolvimento: python -m meter_reader.ui.app [--depurar]
Com motor falso e lote sintético, sem fotos do cliente: python scripts/dev_ui.py
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib.resources import files
from pathlib import Path

import webview

from meter_reader import review, service
from meter_reader.config import ConfigError, get_output_dir
from meter_reader.contracts import Status
from meter_reader.control_sheet import ControlFileError
from meter_reader.detections import DetectionsFileError
from meter_reader.detector import DetectorArtifactError
from meter_reader.extraction import ExtractionFileError
from meter_reader.feedback import SUMMARY_LINES
from meter_reader.parameters import (TEMPLATE_NAME, ParametersFileError, validate_parameters,
                                     write_template)
from meter_reader.reader_model import ReaderArtifactError
from meter_reader.service import AlreadyProcessedError, Engine, InputError, RunCancelled
from meter_reader.triage import TriageArtifactError
from meter_reader.ui.tasks import BackgroundTask

WINDOW_TITLE = "Leitura de medidores"
EXTRACTION_FILE_TYPES = ("Arquivo BaseExtracao (*.csv)",)
SPREADSHEET_FILE_TYPES = ("Planilha do Excel (*.xlsx)",)

# Erros com mensagem escrita para o utilizador, sem valores do cliente
USER_ERRORS = (ConfigError, ExtractionFileError, ControlFileError, DetectionsFileError,
               ParametersFileError, TriageArtifactError, DetectorArtifactError,
               ReaderArtifactError, InputError, AlreadyProcessedError, RunCancelled)


def index_html() -> str:
    """Conteúdo da página, lido do pacote (o arquivo vai no instalador)."""
    return files("meter_reader.ui").joinpath("index.html").read_text(encoding="utf-8")


def _number(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _percent(part: int, total: int) -> str:
    return f"{100 * part / total if total else 0:.1f}%".replace(".", ",")


def summary_view(result: service.RunResult, plan: service.RunPlan) -> dict:
    """Resultado de um processamento, pronto para a página (spec 2.4, ação 6)."""
    total = result.summary.total
    by_status = result.summary.by_status
    cards = [{"label": "Imagens lidas", "count": _number(total), "percent": "100%",
              "kind": "total"}]
    kinds = {Status.APPROVED: "ok", Status.NEEDS_REVIEW: "review"}
    for status, label in SUMMARY_LINES:
        count = by_status[status]
        cards.append({"label": label, "count": _number(count),
                      "percent": _percent(count, total), "kind": kinds.get(status, "other")})
    lines = result.feedback.splitlines()
    notes = [line for line in lines if line.startswith("Validação por Parâmetros")]
    start = next((i for i, line in enumerate(lines) if line.startswith("Atenção")), None)
    warning = "" if start is None else "\n".join(lines[start:])  # cópias antigas (2.3)
    return {
        "message": lines[0], "sheet": lines[1], "cards": cards, "notes": notes,
        "warning": warning, "needs_review": by_status[Status.NEEDS_REVIEW],
        "performance": (f"{service.describe_plan(plan)}. Perfil usado: {result.profile}; "
                        f"{result.ms_per_image:.0f} ms por imagem."),
    }


class Api:
    """Métodos que a página chama.

    A pywebview expõe ao JavaScript os atributos públicos deste objeto; por isso, a
    janela, o motor e a tarefa ficam em atributos privados. O motor e a pasta de saída
    podem ser injetados (scripts/dev_ui.py, testes); senão, vêm da configuração.
    """

    def __init__(self, engine: Engine | None = None, output_root: Path | None = None) -> None:
        self._window = None
        self._engine = engine
        self._output_root = output_root
        self._task = BackgroundTask()
        self._last_control: Path | None = None
        self._queue: list[review.ReviewItem] = []

    # ------------------------------------------------------------------
    # Configuração e diálogos
    # ------------------------------------------------------------------

    def _engine_or_build(self) -> Engine:
        if self._engine is None:
            from meter_reader.cli import build_engine
            self._engine = build_engine()
        return self._engine

    def _output(self) -> Path:
        return self._output_root or get_output_dir()

    def _first(self, result) -> str | None:
        # O diálogo devolve uma sequência de caminhos, ou None se cancelado
        if not result:
            return None
        return str(result[0]) if isinstance(result, (list, tuple)) else str(result)

    def pick_folder(self) -> str | None:
        """Diálogo nativo de pasta (spec 2.4, ação 3.1)."""
        return self._first(self._window.create_file_dialog(webview.FileDialog.FOLDER))

    def pick_extraction_file(self) -> str | None:
        """Diálogo nativo do BaseExtracao (spec 2.4, ação 3.3)."""
        return self._first(self._window.create_file_dialog(
            webview.FileDialog.OPEN, allow_multiple=False, file_types=EXTRACTION_FILE_TYPES))

    def pick_parameters_file(self) -> str | None:
        """Diálogo nativo da planilha de Parâmetros (spec 2.4, ação 3.4.2)."""
        return self._first(self._window.create_file_dialog(
            webview.FileDialog.OPEN, allow_multiple=False, file_types=SPREADSHEET_FILE_TYPES))

    def save_template(self) -> dict:
        """Grava o modelo da planilha de Parâmetros onde o utilizador escolher (3.4.1)."""
        target = self._first(self._window.create_file_dialog(
            webview.FileDialog.SAVE, save_filename=TEMPLATE_NAME,
            file_types=SPREADSHEET_FILE_TYPES))
        if target is None:
            return {"saved": False, "message": "Gravação do modelo cancelada."}
        try:
            path = write_template(target)
        except ParametersFileError as exc:
            return {"saved": False, "message": str(exc)}
        return {"saved": True, "message": f"Modelo gravado: {path.name}"}

    # ------------------------------------------------------------------
    # Conferências antes do processamento
    # ------------------------------------------------------------------

    def check_folder(self, folder: str) -> dict:
        """Confere a pasta das fotos logo depois do diálogo (spec 2.5, item 2)."""
        path = Path(folder)
        if not path.is_dir():
            return {"ok": False, "error": "A pasta das fotos não existe."}
        count = len(service.list_images(path))
        if count == 0:
            return {"ok": False, "error": f"A pasta \"{path.name}\" não contém imagens "
                                          "(.jpg, .jpeg ou .png). Escolha a pasta das fotos."}
        return {"ok": True, "name": path.name, "count": count}

    def check_lot(self, base_path: str) -> dict:
        """Valida o BaseExtracao inteiro e diz se o lote já foi processado (2.5.2.1)."""
        try:
            batch, control_path, exists = service.lot_status(base_path, self._output())
        except (ExtractionFileError, ConfigError) as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "lot": f"{batch.batch_date:%d%m%Y}", "processed": exists,
                "message": service.ALREADY_PROCESSED_MESSAGE}

    def check_parameters(self, path: str) -> dict:
        """Valida a planilha de Parâmetros e devolve os problemas encontrados (2.6.3)."""
        result = validate_parameters(path)
        return {"valid": result.valid, "problems": result.problems,
                "name": Path(path).name}

    # ------------------------------------------------------------------
    # Processamento em segundo plano
    # ------------------------------------------------------------------

    def start_analysis(self, folder: str, base: str, parameters: str | None,
                       complementary: bool) -> bool:
        """Inicia o processamento; False se outra tarefa estiver em andamento."""
        def job(progress, cancelled):
            engine = self._engine_or_build()
            table = None
            if parameters:
                checked = validate_parameters(parameters)
                if not checked.valid:
                    raise ParametersFileError("A planilha de Parâmetros ficou inválida.")
                table = checked.table
            total = len(service.list_images(Path(folder))) if Path(folder).is_dir() else 0
            plan = engine.plan(progress=lambda d, m: progress(d, m, 0))
            result = service.analyze(
                folder, base, complementary=complementary, output_root=self._output(),
                engine=engine, plan=plan, parameters=table, cancelled=cancelled,
                progress=lambda d, m: progress(d, m, total))
            self._last_control = result.control_path
            return summary_view(result, plan)

        return self._task.start(job, user_errors=USER_ERRORS)

    def task_state(self) -> dict:
        """Estado da tarefa, consultado pela página em intervalos curtos."""
        return self._task.snapshot()

    def cancel_task(self) -> None:
        """Pede o cancelamento da tarefa em andamento."""
        self._task.cancel()

    def open_control(self) -> bool:
        """Abre a última planilha de controle no programa padrão (Excel)."""
        if self._last_control is None or not self._last_control.exists():
            return False
        if sys.platform == "win32":
            os.startfile(self._last_control)  # noqa: S606 — arquivo gerado pelo software
            return True
        return False


    # ------------------------------------------------------------------
    # Painel de revisão (T8.5a)
    # ------------------------------------------------------------------

    def review_open(self) -> dict:
        """Monta a fila de pendências de todos os lotes (spec 2.4, ação 2.3) e conta o que
        há no rascunho de uma revisão anterior não salva (T-b′)."""
        try:
            self._queue, warnings = review.pending_queue(self._output())
        except ConfigError as exc:
            return {"count": 0, "warnings": [str(exc)], "draft": 0}
        return {"count": len(self._queue), "warnings": warnings,
                "draft": len(review.load_entries(self._queue))}

    def review_item(self, index: int, mode: str = "original") -> dict | None:
        """Imagens e campos da foto `index` da fila, com o realce `mode`."""
        if not 0 <= index < len(self._queue) or mode not in review.ENHANCEMENTS:
            return None
        return review.item_view(self._queue[index], mode)

    def review_draft(self) -> dict:
        """Conferências do rascunho, pela posição na fila (para continuar de onde parou)."""
        entries = review.load_entries(self._queue)
        return {str(i): {"consumption": e.consumption, "serial": e.serial,
                         "notConsumption": e.not_consumption, "confirmed": e.confirmed}
                for i, e in entries.items()}

    def review_discard(self) -> None:
        """Descarta o rascunho da revisão anterior."""
        review.discard_drafts(self._queue)

    def review_save_entry(self, index: int, consumption: str, serial: str,
                          not_consumption: bool, confirmed: bool) -> dict:
        """Grava a foto no rascunho. Com `confirmed`, confere antes os campos (Próxima)."""
        if not 0 <= index < len(self._queue):
            return {"ok": False, "problems": ["Foto fora da fila."]}
        entry = review.Entry(consumption, serial.upper(), bool(not_consumption), False)
        problems = entry.problems() if confirmed else []
        if not problems:
            entry = review.Entry(entry.consumption, entry.serial, entry.not_consumption,
                                 bool(confirmed))
        review.save_entry(self._queue[index], entry)
        return {"ok": not problems, "problems": problems}

    def review_commit(self) -> dict:
        """Salvar e encerrar: grava as planilhas, o histórico e move as fotos aprovadas.
        Com a planilha ou o histórico aberto, devolve "locked" e nada daquele lote muda."""
        entries = review.load_entries(self._queue)
        try:
            totals = review.commit(self._queue, entries)
        except review.ReviewLockedError as exc:
            return {"status": "locked", "file": exc.file_name}
        except (ControlFileError, OSError):
            return {"status": "error",
                    "message": "Não foi possível gravar. O rascunho foi mantido."}
        return {"status": "ok", **totals}


def run(api: Api, debug: bool = False) -> None:
    """Abre a janela com a Api indicada. Fechar a janela encerra o programa (E12)."""
    window = webview.create_window(WINDOW_TITLE, html=index_html(), js_api=api,
                                   width=1280, height=800, min_size=(1024, 680),
                                   background_color="#F7F8F7")
    api._window = window
    # edgechromium força o WebView2: sem ele, a janela não abre, em vez de cair no
    # motor antigo do Internet Explorer
    webview.start(gui="edgechromium", debug=debug)


def main(argv: list[str] | None = None) -> None:
    """Ponto de entrada do atalho meter-reader-app."""
    parser = argparse.ArgumentParser(prog="meter-reader-app")
    parser.add_argument("--depurar", action="store_true",
                        help="Abre as ferramentas de desenvolvedor do WebView2.")
    args = parser.parse_args(argv)
    run(Api(), debug=args.depurar)


if __name__ == "__main__":
    main()
