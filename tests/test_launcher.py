"""Testes da abertura pelo atalho (ET9, T9.9): nenhuma falha ao abrir fica em silêncio."""

from __future__ import annotations

import subprocess
import sys
import types

import pytest

from meter_reader.config import config_dir
from meter_reader.ui import launcher

APP_MODULE = "meter_reader.ui.app"


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Captura a mensagem em vez de abrir a caixa do Windows."""
    messages: list[str] = []
    monkeypatch.setattr(launcher, "_show", messages.append)
    return messages


def test_failure_to_open_is_logged_and_shown(monkeypatch, shown) -> None:
    # None em sys.modules faz o import falhar, como uma DLL ausente faria
    monkeypatch.setitem(sys.modules, APP_MODULE, None)
    assert launcher.main([]) == 1
    log = config_dir() / launcher.LOG_NAME
    assert "Traceback" in log.read_text(encoding="utf-8")
    assert len(shown) == 1 and str(log) in shown[0]


def test_error_inside_the_window_is_also_shown(monkeypatch, shown) -> None:
    def broken(argv):
        raise OSError("falha simulada")
    monkeypatch.setitem(sys.modules, APP_MODULE, types.SimpleNamespace(main=broken))
    assert launcher.main([]) == 1
    assert "falha simulada" in shown[0]


def test_success_passes_arguments_and_shows_nothing(monkeypatch, shown) -> None:
    calls: list = []
    monkeypatch.setitem(sys.modules, APP_MODULE, types.SimpleNamespace(main=calls.append))
    assert launcher.main(["--depurar"]) == 0
    assert calls == [["--depurar"]] and shown == []


def test_argument_errors_keep_their_exit_code(monkeypatch, shown) -> None:
    def exits(argv):
        raise SystemExit(2)
    monkeypatch.setitem(sys.modules, APP_MODULE, types.SimpleNamespace(main=exits))
    with pytest.raises(SystemExit):
        launcher.main([])
    assert shown == []


def test_launcher_does_not_import_torch() -> None:
    # Se o próprio lançador carregasse o torch, a falha da T9.8 continuaria silenciosa
    code = "import sys, meter_reader.ui.launcher; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "False"
