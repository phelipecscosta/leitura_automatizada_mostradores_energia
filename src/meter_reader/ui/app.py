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
from dataclasses import replace
import base64
import json
import os
import sys
import time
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
from meter_reader.overview import overview as read_overview
from meter_reader.parameters import (TEMPLATE_NAME, ParametersFileError, validate_parameters,
                                     write_template)
from meter_reader.reader_model import ReaderArtifactError
from meter_reader.service import AlreadyProcessedError, Engine, InputError, RunCancelled
from meter_reader.triage import TriageArtifactError
from meter_reader.ui.tasks import BackgroundTask

WINDOW_TITLE = "NeoVision"
EXTRACTION_FILE_TYPES = ("Arquivo BaseExtracao (*.csv)",)
SPREADSHEET_FILE_TYPES = ("Planilha do Excel (*.xlsx)",)
# Última pasta usada nos diálogos, por máquina e utilizador (pedido do autor, T8.6)
INTERFACE_FILE = "interface.json"
# [Dados sensíveis] O logo identifica o cliente: fica fora dos repositórios, na pasta de
# configuração da máquina (marca\logo_cliente.png, .jpg ou .svg)
BRAND_FOLDER = "marca"
BRAND_STEM = "logo_cliente"
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".svg": "image/svg+xml"}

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


# Gráfico do resultado (pedido do autor, T8.6): 4 grupos, como pede o design system para
# gráficos de rosca (2 a 5 categorias); as rejeições ficam detalhadas na legenda
_REJECTIONS = ((Status.REJECTED_LOW_QUALITY, "Baixa qualidade"),
               (Status.REJECTED_MULTIPLE, "Múltiplos medidores"),
               (Status.REJECTED_OTHER, "Não são medidores"),
               (Status.REJECTED_CORRUPTED, "Arquivo corrompido ou vazio"),
               (Status.REJECTED_NOT_LISTED, "Fora do BaseExtracao"))
# Na situação acumulada entra também a decisão do painel (F-b), que um processamento não gera
_REJECTIONS_ALL = _REJECTIONS + ((Status.REJECTED_NOT_CONSUMPTION, "Função não é consumo"),)


def duration_text(seconds: float) -> str:
    """Duração legível: "48 s", "2 min 05 s" ou "1 h 02 min"."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {sec:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def _groups(by_status, total: int, rejections=_REJECTIONS) -> list[dict]:
    def item(label, count, kind, parts=()):
        return {"label": label, "count": count, "count_text": _number(count),
                "percent": _percent(count, total), "kind": kind, "parts": list(parts)}

    parts = [item(label, by_status[status], "part") for status, label in rejections]
    return [item("Aprovadas", by_status[Status.APPROVED], "ok"),
            item("Precisam de verificação", by_status[Status.NEEDS_REVIEW], "review"),
            item("Rejeitadas", sum(p["count"] for p in parts), "rejected", parts),
            item("Não processadas (fora dos Parâmetros)", by_status[Status.NOT_PROCESSED],
                 "skipped")]


def summary_view(result: service.RunResult, plan: service.RunPlan,
                 elapsed: float | None = None) -> dict:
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
    control = Path(result.control_path)
    performance = (f"{service.describe_plan(plan)}. Perfil usado: {result.profile}; "
                   f"{result.ms_per_image:.0f} ms por imagem.")
    if elapsed is not None:
        performance += f" Tempo total do lote: {duration_text(elapsed)}."
    return {
        "message": lines[0], "sheet": lines[1], "cards": cards, "notes": notes,
        "warning": warning, "needs_review": by_status[Status.NEEDS_REVIEW],
        "performance": performance,
        "total": _number(total), "groups": _groups(by_status, total),
        "lot_path": str(control.parent), "sheet_path": str(control),
        "sheet_action": "atualizada" if "atualizada" in lines[1] else "gerada",
        "parameters_active": any("ativa (" in n for n in notes),
    }


def overview_view(output_root: Path) -> dict:
    """Situação acumulada de todos os lotes, para a abertura do programa (T9.10, O-a)."""
    data = read_overview(output_root)
    by_status, total = data.by_status, data.total
    lots = [{"lot": f"{lot.date:%d/%m/%Y}", "total": _number(lot.total),
             "approved": _number(lot.by_status[Status.APPROVED]),
             "review": _number(lot.by_status[Status.NEEDS_REVIEW]),
             "rejected": _number(lot.rejected),
             "not_processed": _number(lot.by_status[Status.NOT_PROCESSED])}
            for lot in data.lots]
    count = len(lots)
    title = (f"Situação acumulada da pasta ({count} lote{'s' if count != 1 else ''})"
             if count else "Nenhum lote processado ainda")
    return {"title": title, "total": _number(total), "lots": lots,
            "groups": _groups(by_status, total, _REJECTIONS_ALL),
            "needs_review": by_status[Status.NEEDS_REVIEW], "warnings": data.warnings}


class Api:
    """Métodos que a página chama.

    A pywebview expõe ao JavaScript os atributos públicos deste objeto; por isso, a
    janela, o motor e a tarefa ficam em atributos privados. O motor e a pasta de saída
    podem ser injetados (scripts/dev_ui.py, testes); senão, vêm da configuração.
    """

    def __init__(self, engine: Engine | None = None, output_root: Path | None = None,
                 settings_dir=service.config_dir, brand_dir=None, folder_dialog=None) -> None:
        self._window = None
        self._folder_dialog = folder_dialog  # None: o diálogo nativo (testes injetam outro)
        self._settings_dir = settings_dir
        # Logo da concessionária: só na máquina, nunca no repositório (instruções 6.2)
        self._brand_dir = brand_dir or (lambda: service.config_dir() / BRAND_FOLDER)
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

    def _last_dir(self) -> str:
        """Pasta inicial dos diálogos: a última usada; na primeira vez, Documentos."""
        try:
            data = json.loads((self._settings_dir() / INTERFACE_FILE).read_text(encoding="utf-8"))
            last = Path(data["ultima_pasta"])
            if last.is_dir():
                return str(last)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        documents = Path.home() / "Documents"
        return str(documents) if documents.is_dir() else ""

    def _remember(self, chosen: str | None, is_folder: bool) -> str | None:
        """Guarda a pasta do que foi escolhido, para o próximo diálogo abrir nela."""
        if chosen:
            folder = Path(chosen) if is_folder else Path(chosen).parent
            try:
                target = self._settings_dir() / INTERFACE_FILE
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps({"ultima_pasta": str(folder)}, ensure_ascii=False),
                                  encoding="utf-8")
            except OSError:
                pass  # sem a lembrança, o diálogo só abre em Documentos
        return chosen

    def pick_folder(self) -> str | None:
        """Diálogo nativo de pasta (spec 2.4, ação 3.1), aberto na última pasta usada."""
        from meter_reader.ui.folder_dialog import FolderDialogError, pick_folder
        native = self._folder_dialog or pick_folder
        try:
            chosen = native(self._last_dir(), "Escolha a pasta das fotos", WINDOW_TITLE)
        except FolderDialogError:  # fora do Windows ou falha: o diálogo da pywebview
            chosen = self._first(self._window.create_file_dialog(
                webview.FileDialog.FOLDER, directory=self._last_dir()))
        return self._remember(chosen, True)

    def brand(self) -> dict:
        """Logo do cliente como data URL, se houver um na pasta de configuração."""
        for suffix, mime in _IMAGE_TYPES.items():
            path = self._brand_dir() / f"{BRAND_STEM}{suffix}"
            try:
                data = path.read_bytes()
            except OSError:
                continue
            return {"client_logo": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}
        return {"client_logo": None}

    def pick_extraction_file(self) -> str | None:
        """Diálogo nativo do BaseExtracao (spec 2.4, ação 3.3)."""
        return self._remember(self._first(self._window.create_file_dialog(
            webview.FileDialog.OPEN, directory=self._last_dir(), allow_multiple=False,
            file_types=EXTRACTION_FILE_TYPES)), False)

    def pick_parameters_file(self) -> str | None:
        """Diálogo nativo da planilha de Parâmetros (spec 2.4, ação 3.4.2)."""
        return self._remember(self._first(self._window.create_file_dialog(
            webview.FileDialog.OPEN, directory=self._last_dir(), allow_multiple=False,
            file_types=SPREADSHEET_FILE_TYPES)), False)

    def save_template(self) -> dict:
        """Grava o modelo da planilha de Parâmetros onde o utilizador escolher (3.4.1)."""
        target = self._first(self._window.create_file_dialog(
            webview.FileDialog.SAVE, directory=self._last_dir(), save_filename=TEMPLATE_NAME,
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
            started = time.monotonic()
            result = service.analyze(
                folder, base, complementary=complementary, output_root=self._output(),
                engine=engine, plan=plan, parameters=table, cancelled=cancelled,
                progress=lambda d, m: progress(d, m, total))
            self._last_control = result.control_path
            return summary_view(result, plan, time.monotonic() - started)

        return self._task.start(job, user_errors=USER_ERRORS)

    def task_state(self) -> dict:
        """Estado da tarefa, consultado pela página em intervalos curtos."""
        return self._task.snapshot()

    def cancel_task(self) -> None:
        """Pede o cancelamento da tarefa em andamento."""
        self._task.cancel()

    def open_lot(self) -> bool:
        """Abre no Explorador a pasta do lote do último processamento."""
        if self._last_control is None or not self._last_control.parent.is_dir():
            return False
        if sys.platform == "win32":
            os.startfile(self._last_control.parent)  # noqa: S606 — pasta gerada pelo software
            return True
        return False

    def show_control(self) -> bool:
        """Abre no Explorador a pasta do lote com a planilha de controle selecionada."""
        if self._last_control is None or not self._last_control.exists():
            return False
        if sys.platform == "win32":
            import subprocess
            subprocess.Popen(["explorer", "/select,", str(self._last_control)])  # noqa: S603, S607
            return True
        return False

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

    def overview(self) -> dict:
        """Situação acumulada da pasta de saída; um erro de configuração vira mensagem."""
        try:
            return overview_view(self._output())
        except ConfigError as exc:
            return {"error": str(exc)}

    def review_open(self) -> dict:
        """Monta a fila de pendências de todos os lotes (spec 2.4, ação 2.3) e conta o que
        há no rascunho de uma revisão anterior não salva (T-b′)."""
        try:
            self._queue, warnings = review.pending_queue(self._output())
        except ConfigError as exc:
            return {"count": 0, "warnings": [str(exc)], "draft": 0}
        return {"count": len(self._queue), "warnings": warnings,
                "draft": len(review.load_entries(self._queue))}

    def audit_lots(self) -> dict:
        """Lotes com aprovadas ainda não auditadas, para o diálogo do "Auditar" (S-a)."""
        try:
            lots = review.audit_lots(self._output())
        except ConfigError as exc:
            return {"lots": [], "error": str(exc)}
        return {"lots": [{**lot, "label": f"{lot['lot'][:2]}/{lot['lot'][2:4]}/{lot['lot'][4:]}"}
                         for lot in lots]}

    def audit_open(self, lot: str) -> dict:
        """Monta a fila da auditoria do lote (T8.6), das menos para as mais confiáveis."""
        try:
            self._queue, warnings = review.audit_queue(self._output(), lot)
        except (ConfigError, ValueError, OSError):
            return {"count": 0, "warnings": ["O lote escolhido não pôde ser aberto."],
                    "draft": 0}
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
                         "notConsumption": e.not_consumption, "confirmed": e.confirmed,
                         "illegibleConsumption": e.illegible_consumption,
                         "illegibleSerial": e.illegible_serial}
                for i, e in entries.items()}

    def review_discard(self) -> None:
        """Descarta o rascunho da revisão anterior."""
        review.discard_drafts(self._queue)

    def review_save_entry(self, index: int, consumption: str, serial: str,
                          not_consumption: bool, confirmed: bool,
                          illegible_consumption: bool = False,
                          illegible_serial: bool = False) -> dict:
        """Grava a foto no rascunho. Com `confirmed`, confere antes os campos (Validar)."""
        if not 0 <= index < len(self._queue):
            return {"ok": False, "problems": ["Foto fora da fila."]}
        entry = review.Entry(consumption, serial.upper(), bool(not_consumption), False,
                             bool(illegible_consumption), bool(illegible_serial))
        problems = entry.problems() if confirmed else []
        if not problems:
            entry = replace(entry, confirmed=bool(confirmed))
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
    # text_select: a pywebview bloqueia a seleção de texto por padrão (pedido do autor)
    window = webview.create_window(WINDOW_TITLE, html=index_html(), js_api=api, text_select=True,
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
