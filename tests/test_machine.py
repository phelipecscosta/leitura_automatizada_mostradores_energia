"""Testes da descrição da máquina para a aba Execução (E115; T8.2)."""

from __future__ import annotations

from meter_reader import machine


def test_description_has_cpu_cores_and_never_fails() -> None:
    text = machine.describe_machine()
    assert "núcleos lógicos" in text and text.split("; ")[0]


def test_missing_memory_is_left_out(monkeypatch) -> None:
    monkeypatch.setattr(machine, "memory_gb", lambda: None)
    assert "RAM" not in machine.describe_machine()


def test_memory_uses_decimal_comma(monkeypatch) -> None:
    monkeypatch.setattr(machine, "memory_gb", lambda: 31.7)
    assert machine.describe_machine().endswith("32 GB de RAM")
