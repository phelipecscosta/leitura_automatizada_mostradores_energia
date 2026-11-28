"""Testes da auditoria das aprovadas (T8.6), com lote sintético e motor falso."""

from __future__ import annotations

import csv
import os
from dataclasses import replace
from datetime import date, datetime

import pytest
from engine_fakes import BASE_NAME, fake_engine, make_lot

from meter_reader import history, review, service
from meter_reader.config import DATA_DIR_VAR
from meter_reader.contracts import MeterType, Reason, Review, Status
from meter_reader.control_sheet import read_control, write_control
from meter_reader.detections import FieldRecord, PhotoRecord, load_detections, save_detections
from meter_reader.service import RunPlan
from meter_reader.ui.app import Api

LOT = "20052026"


@pytest.fixture
def approved(tmp_path, monkeypatch):
    """Lote processado com as 2 fotos de Verificar passadas para aprovadas automáticas."""
    monkeypatch.delenv(DATA_DIR_VAR, raising=False)
    photos, out = make_lot(tmp_path)
    service.analyze(photos, photos / BASE_NAME, complementary=False, output_root=out,
                    engine=fake_engine(tmp_path / "config"), plan=RunPlan(1, 0, 1),
                    now=lambda: datetime(2026, 11, 10, 16))
    lot = out / LOT
    control = lot / f"Controle_{LOT}.xlsx"
    rows, executions = read_control(control)
    values = {"medidor1.jpg": ("A1", 10), "medidor2.JPG": ("A2", 20)}
    rows = [replace(r, status=Status.APPROVED, reason=None, meter_number=values[r.photo_name][0],
                    reading=values[r.photo_name][1], function="03")
            if r.photo_name in values else r for r in rows]
    write_control(control, rows, executions)
    (lot / "Aprovadas").mkdir(exist_ok=True)
    for name in values:
        os.replace(lot / "Verificar" / name, lot / "Aprovadas" / name)
    return out


def _set_confidence(out, confidences: dict[str, float]) -> None:
    path = out / LOT / "Arquivos do sistema" / f"Deteccoes_{LOT}.json"
    records = load_detections(path)
    updated = [replace(records[name], consumption=replace(records[name].consumption, text="10",
                                                          confidence=conf),
                       function_p_consumption=0.99)
               for name, conf in confidences.items()]
    save_detections(path, updated, [])


def _set_review(out, name: str, value: Review) -> None:
    control = out / LOT / f"Controle_{LOT}.xlsx"
    rows, executions = read_control(control)
    write_control(control, [replace(r, review=value) if r.photo_name == name else r
                            for r in rows], executions)


def _rows(out) -> dict:
    return {r.photo_name: r for r in read_control(out / LOT / f"Controle_{LOT}.xlsx")[0]}


def test_photo_confidence_is_the_weakest_of_reading_and_function() -> None:
    field = FieldRecord(None, "display_digital", "10", -0.05, True, 0.80)
    record = PhotoRecord("f.jpg", "Digital", field, field, "03", 0.75, True)
    assert review.photo_confidence(record, MeterType.DIGITAL) == 0.75
    assert review.photo_confidence(record, MeterType.CYCLOMETRIC) == 0.80
    old = replace(record, consumption=replace(field, confidence=None))  # lote antigo
    assert review.photo_confidence(old, MeterType.CYCLOMETRIC) == pytest.approx(0.9512, 1e-3)
    assert review.photo_confidence(None, MeterType.DIGITAL) is None


def test_queue_starts_with_the_least_confident_and_ends_with_verified(approved) -> None:
    _set_confidence(approved, {"medidor1.jpg": 0.95, "medidor2.JPG": 0.60})
    assert review.audit_lots(approved) == [{"lot": LOT, "count": 2, "audited": 0}]
    items, warnings = review.audit_queue(approved, LOT)
    assert warnings == [] and [i.path.name for i in items] == ["medidor2.JPG", "medidor1.jpg"]
    _set_review(approved, "medidor2.JPG", Review.VERIFIED)  # já conferida por uma pessoa
    items, _ = review.audit_queue(approved, LOT)
    assert [i.path.name for i in items] == ["medidor1.jpg", "medidor2.JPG"]
    view = review.item_view(items[0])
    assert (view["audit"], view["confidence"], view["verified"]) == (True, 95, False)
    assert (view["consumption"], view["serial"]) == ("10", "A1")  # valores aprovados
    assert view["consumption_ok"] and view["serial_ok"]


def test_confirmed_and_corrected_stay_in_aprovadas_and_can_be_audited_again(approved) -> None:
    items, _ = review.audit_queue(approved, LOT)
    by_name = {i.path.name: n for n, i in enumerate(items)}
    entries = {by_name["medidor1.jpg"]: review.Entry("0010", "A1", False, True),
               by_name["medidor2.JPG"]: review.Entry("21", "A2", False, True)}
    review.save_entry(items[0], entries[0])
    totals = review.commit(items, entries, now=datetime(2026, 11, 28, 15), user="auditor")
    assert (totals["confirmed"], totals["corrected"], totals["approved"]) == (1, 1, 0)
    rows = _rows(approved)
    assert rows["medidor1.jpg"].review is Review.AUDIT_CONFIRMED
    assert (rows["medidor2.JPG"].review, rows["medidor2.JPG"].reading) == (
        Review.AUDIT_CORRECTED, 21)
    assert all(rows[n].status is Status.APPROVED for n in ("medidor1.jpg", "medidor2.JPG"))
    assert (approved / LOT / "Aprovadas" / "medidor2.JPG").exists()
    log = approved / LOT / "Arquivos do sistema" / f"Historico_{LOT}.csv"
    with log.open(encoding="utf-8-sig", newline="") as handle:
        actions = [r[2] for r in csv.reader(handle, delimiter=";")]
    assert actions.count("Auditoria") == 2
    assert not review.draft_path(approved / LOT, audit=True).exists()
    assert review.audit_lots(approved) == [{"lot": LOT, "count": 2, "audited": 2}]
    items, _ = review.audit_queue(approved, LOT)  # Q-b′: continuam na fila
    assert {review.item_view(i)["audited"] for i in items} == {
        "Auditada - confirmada", "Auditada - corrigida"}
    _set_review(approved, "medidor1.jpg", None)  # só a outra auditada: vai para o fim
    assert [i.path.name for i in review.audit_queue(approved, LOT)[0]] == [
        "medidor1.jpg", "medidor2.JPG"]
    items, _ = review.audit_queue(approved, LOT)
    again = {n: review.Entry("21", "A2", False, True)
             for n, i in enumerate(items) if i.path.name == "medidor2.JPG"}
    assert review.commit(items, again)["confirmed"] == 1  # reauditada sem mudança
    assert _rows(approved)["medidor2.JPG"].review is Review.AUDIT_CONFIRMED


def test_not_consumption_rejects_the_photo(approved) -> None:
    items, _ = review.audit_queue(approved, LOT)
    totals = review.commit(items, {0: review.Entry("", "A1", True, True)})
    name = items[0].path.name
    assert (totals["rejected"], totals["not_consumption"]) == (1, 1)
    row = _rows(approved)[name]
    assert (row.status, row.reason, row.review) == (
        Status.REJECTED_NOT_CONSUMPTION, Reason.WRONG_FUNCTION_DISPLAY,
        Review.AUDIT_NOT_CONSUMPTION)
    assert (approved / LOT / "Rejeitadas" / "Função incorreta" / name).exists()
    assert len(review.audit_queue(approved, LOT)[0]) == 1


def test_manual_approval_is_remembered_after_an_audit(approved) -> None:
    lot = approved / LOT
    after = _rows(approved)["medidor2.JPG"]
    before = replace(after, status=Status.NEEDS_REVIEW, reason=Reason.READING_MISMATCH)
    history.append(history.history_path(lot, date(2026, 5, 20)),
                   [history.change_line(history.VERIFICATION, before, after)])
    _set_review(approved, "medidor2.JPG", Review.VERIFIED)
    items, _ = review.audit_queue(approved, LOT)
    review.commit(items, {n: review.Entry(str(i.row.reading), i.row.meter_number, False, True)
                          for n, i in enumerate(items)})
    items, _ = review.audit_queue(approved, LOT)
    assert [(i.path.name, i.manual) for i in items] == [("medidor1.jpg", False),
                                                        ("medidor2.JPG", True)]
    assert review.item_view(items[1])["verified"] is True


def test_audit_draft_is_separate_from_the_verification_draft(approved) -> None:
    items, _ = review.audit_queue(approved, LOT)
    review.save_entry(items[0], review.Entry("10", "A1", False, False))
    assert review.draft_path(approved / LOT, audit=True).exists()
    assert not review.draft_path(approved / LOT).exists()
    assert review.load_entries(items) == {0: review.Entry("10", "A1", False, False)}


def test_api_audit_flow(approved, tmp_path) -> None:
    api = Api(fake_engine(tmp_path / "config"), approved)
    assert api.audit_lots() == {"lots": [{"lot": LOT, "label": "20/05/2026", "count": 2,
                                          "audited": 0}]}
    opened = api.audit_open(LOT)
    assert (opened["count"], opened["draft"]) == (2, 0)
    assert api.review_item(0)["audit"] is True
    assert api.review_save_entry(0, "10", "a1", False, True)["ok"] is True
    result = api.review_commit()
    assert result["status"] == "ok" and result["confirmed"] + result["corrected"] == 1
    assert api.audit_lots()["lots"][0]["audited"] == 1
    assert api.review_open()["count"] == 0  # a fila da verificação volta a ser a normal


def test_audit_illegible_number_keeps_the_reading(approved) -> None:
    items, _ = review.audit_queue(approved, LOT)
    name = items[0].path.name
    review.commit(items, {0: review.Entry(str(items[0].row.reading), "", False, True,
                                          illegible_serial=True)})
    row = _rows(approved)[name]
    assert (row.status, row.review, row.meter_number, row.reading) == (
        Status.REJECTED_LOW_QUALITY, Review.AUDIT_ILLEGIBLE, None, items[0].row.reading)
    assert (approved / LOT / "Rejeitadas" / "Baixa qualidade" / name).exists()
