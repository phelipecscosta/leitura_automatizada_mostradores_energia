"""Abertura da janela pelo atalho do programa instalado (ET9, T9.9).

O atalho roda o Python sem console (NeoVision.exe, cópia do pythonw.exe). Sem console,
uma falha ao abrir, como uma DLL ausente ao carregar o torch, encerraria o programa em
silêncio (achado da T9.8). Este módulo não importa nada pesado: carrega a janela e, se
algo falhar, grava o erro num log da pasta de configuração e o mostra numa caixa de
mensagem do Windows.

Uso: NeoVision.exe -m meter_reader.ui.launcher  (ou o comando meter-reader-app)
"""

from __future__ import annotations

import importlib
import sys
import traceback
from datetime import datetime
from pathlib import Path

from meter_reader.config import config_dir

LOG_NAME = "erro_abertura.log"
TITLE = "NeoVision"


def _show(message: str) -> None:
    """Caixa de erro do Windows; fora do Windows, a saída de erro."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, TITLE, 0x10)  # ícone de erro
    else:
        print(message, file=sys.stderr)


def report(error: BaseException) -> Path:
    """Grava o erro completo no log e mostra um resumo com o caminho dele."""
    folder = config_dir()
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / LOG_NAME
    detail = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    log.write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n{detail}", encoding="utf-8")
    summary = f"{type(error).__name__}: {error}"[:300]
    _show("O NeoVision não conseguiu abrir.\n\n" + summary +
          f"\n\nO registro completo está em:\n{log}\n\n"
          "Execute o instalador de novo. Se o erro continuar, envie esse arquivo ao "
          "suporte do NeoVision.")
    return log


def main(argv: list[str] | None = None) -> int:
    """Abre a janela; qualquer falha vira uma mensagem visível, e não um silêncio."""
    try:
        # import_module, e não "from ... import": a janela (e o torch) só carregam aqui
        app = importlib.import_module("meter_reader.ui.app")
        app.main(argv)
    except SystemExit:  # --help e erros de argumento do argparse seguem como são
        raise
    except BaseException as error:  # noqa: BLE001 - qualquer falha precisa aparecer
        report(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
