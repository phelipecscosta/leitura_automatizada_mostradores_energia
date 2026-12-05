"""Testes da situação acumulada (ET9, T9.10): só planilhas sintéticas, em pasta temporária."""

from __future__ import annotations

from datetime import date

from meter_reader import control_sheet as cs
from meter_reader.contracts import (REJECTION_CORRUPTED, TRIAGE_REJECTIONS, ControlRow,
                                    MeterType, Reason, Status)
from meter_reader.overview import overview


def _approved(name: str) -> ControlRow:
    return ControlRow(name, "00123A", "03", 4567, Status.APPROVED, None, MeterType.DIGITAL)


def _review(name: str) -> ControlRow:
    return ControlRow(name, None, None, None, Status.NEEDS_REVIEW, Reason.LOW_CONFIDENCE,
                      MeterType.CYCLOMETRIC)


def _lot(root, day: date, rows) -> None:
    folder = root / f"{day:%d%m%Y}"
    folder.mkdir(parents=True)
    cs.write_control(folder / cs.control_file_name(day), rows, [])


def test_sums_current_status_of_all_lots(tmp_path) -> None:
    _lot(tmp_path, date(2026, 5, 22), [_approved("a.jpg"), _review("b.jpg"),
                                       ControlRow.rejected("c.jpg", REJECTION_CORRUPTED)])
    _lot(tmp_path, date(2026, 5, 20), [_review("d.jpg"), _review("e.jpg"),
                                       ControlRow.rejected("f.jpg", TRIAGE_REJECTIONS["outros"])])
    result = overview(tmp_path)
    assert result.total == 6 and result.warnings == []
    assert result.by_status[Status.NEEDS_REVIEW] == 3
    assert result.by_status[Status.APPROVED] == 1
    # Em ordem de data, com rejeitadas somadas por lote
    assert [f"{lot.date:%d%m%Y}" for lot in result.lots] == ["20052026", "22052026"]
    assert [lot.rejected for lot in result.lots] == [1, 1]


def test_empty_or_missing_folder_has_no_lots(tmp_path) -> None:
    assert overview(tmp_path).lots == []
    assert overview(tmp_path / "nao_existe").total == 0


def test_unreadable_or_missing_sheet_becomes_a_warning(tmp_path) -> None:
    _lot(tmp_path, date(2026, 5, 22), [_approved("a.jpg")])
    (tmp_path / "21052026").mkdir()  # lote sem planilha
    broken = tmp_path / "20052026"
    broken.mkdir()
    (broken / "Controle_20052026.xlsx").write_bytes(b"isto nao e um xlsx")
    result = overview(tmp_path)
    assert result.total == 1 and len(result.warnings) == 2
    assert all("Lote" in w for w in result.warnings)


def test_other_folders_are_ignored(tmp_path) -> None:
    (tmp_path / "Outra pasta").mkdir()
    _lot(tmp_path, date(2026, 7, 3), [_review("a.jpg")])
    assert len(overview(tmp_path).lots) == 1
