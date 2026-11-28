"""Janela nativa da interface (E12; D1′; ET8, T8.1).

A janela da pywebview (WebView2 no Windows) exibe o index.html e expõe a classe
Api ao JavaScript (window.pywebview.api). O motor roda no mesmo processo (D1′),
sem servidor nem porta local. Nesta tarefa, "Analisar fotos" só exercita os
diálogos nativos e uma tarefa de prova com progresso; o processamento real
entra na T8.4.

Uso em desenvolvimento: python -m meter_reader.ui.app [--depurar]
"""

from __future__ import annotations

import argparse
from functools import partial
from importlib.resources import files

import webview

from meter_reader.ui.tasks import BackgroundTask, proof_job

WINDOW_TITLE = "Leitura de medidores"
PROOF_STEPS = 50
EXTRACTION_FILE_TYPES = ("Arquivo BaseExtracao (*.csv)",)


def index_html() -> str:
    """Conteúdo da página, lido do pacote (o arquivo vai no instalador)."""
    return files("meter_reader.ui").joinpath("index.html").read_text(encoding="utf-8")


class Api:
    """Métodos que a página chama.

    A pywebview expõe ao JavaScript os atributos públicos deste objeto; por
    isso, a janela e a tarefa ficam em atributos privados.
    """

    def __init__(self) -> None:
        self._window = None
        self._task = BackgroundTask()

    def _first(self, result) -> str | None:
        # O diálogo devolve uma sequência de caminhos, ou None se cancelado
        return str(result[0]) if result else None

    def pick_folder(self) -> str | None:
        """Diálogo nativo de pasta (spec 2.4, ação 3.1)."""
        return self._first(self._window.create_file_dialog(webview.FileDialog.FOLDER))

    def pick_extraction_file(self) -> str | None:
        """Diálogo nativo do BaseExtracao (spec 2.4, ação 3.3)."""
        return self._first(self._window.create_file_dialog(
            webview.FileDialog.OPEN, allow_multiple=False, file_types=EXTRACTION_FILE_TYPES))

    def start_proof(self) -> bool:
        """Inicia a tarefa de prova; False se outra estiver em andamento."""
        return self._task.start(partial(proof_job, steps=PROOF_STEPS), PROOF_STEPS)

    def task_state(self) -> dict:
        """Estado da tarefa, consultado pela página em intervalos curtos."""
        return self._task.snapshot()

    def cancel_task(self) -> None:
        """Pede o cancelamento da tarefa em andamento."""
        self._task.cancel()


def main(argv: list[str] | None = None) -> None:
    """Abre a janela. Fechar a janela encerra o programa (E12)."""
    parser = argparse.ArgumentParser(prog="meter-reader-app")
    parser.add_argument("--depurar", action="store_true",
                        help="Abre as ferramentas de desenvolvedor do WebView2.")
    args = parser.parse_args(argv)
    api = Api()
    window = webview.create_window(WINDOW_TITLE, html=index_html(), js_api=api,
                                   width=1280, height=800, min_size=(1024, 680),
                                   background_color="#F7F8F7")
    api._window = window
    # edgechromium força o WebView2: sem ele, a janela não abre, em vez de cair no
    # motor antigo do Internet Explorer
    webview.start(gui="edgechromium", debug=args.depurar)


if __name__ == "__main__":
    main()
