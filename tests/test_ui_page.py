"""Testes da página da interface (T8.1)."""

from __future__ import annotations

from importlib.resources import files

PAGE = files("meter_reader.ui").joinpath("index.html").read_text(encoding="utf-8")


def test_page_is_packaged_with_both_main_buttons() -> None:
    # Spec 2.4, ação 2.2: "Analisar fotos" e "Auditar" sempre visíveis
    assert "Analisar fotos" in PAGE and "Auditar" in PAGE


def test_page_loads_nothing_from_outside() -> None:
    # A janela funciona sem internet e não envia nada para fora da máquina
    assert "http://" not in PAGE and "https://" not in PAGE
