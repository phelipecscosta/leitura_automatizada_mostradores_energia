"""Testes da fila e das imagens do painel de revisão (T8.5a), com lote sintético."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import pytest
from engine_fakes import BASE_NAME, fake_engine, make_lot
from PIL import Image

from meter_reader import review, service
from meter_reader.config import DATA_DIR_VAR
from meter_reader.contracts import Reason, Review, wrong_function
from meter_reader.control_sheet import read_control, write_control
from meter_reader.service import RunPlan


@pytest.fixture
def processed(tmp_path, monkeypatch):
    """Lote sintético processado com o motor falso: 2 fotos em Verificar."""
    monkeypatch.delenv(DATA_DIR_VAR, raising=False)
    photos, out = make_lot(tmp_path)
    service.analyze(photos, photos / BASE_NAME, complementary=False, output_root=out,
                    engine=fake_engine(tmp_path / "config"), plan=RunPlan(1, 0, 1),
                    now=lambda: datetime(2026, 11, 10, 16))
    return out


def test_queue_lists_the_photos_in_verificar_with_annotations(processed) -> None:
    items, warnings = review.pending_queue(processed)
    assert warnings == []
    assert [i.path.name for i in items] == ["medidor1.jpg", "medidor2.JPG"]
    first = items[0]
    assert first.lot == "20052026" and first.path.parent.name == "Verificar"
    assert (first.annotated.expected_meter_number, first.annotated.reading) == ("A1", 10)
    assert first.record is not None and first.record.consumption.box == (10.0, 10.0, 40.0, 20.0)


def test_queue_warns_about_folder_and_sheet_divergences(processed) -> None:
    lot = processed / "20052026"
    (lot / "Verificar" / "medidor1.jpg").unlink()               # apagada à mão
    (lot / "Verificar" / "estranha.jpg").write_bytes(b"x")      # colocada à mão
    items, warnings = review.pending_queue(processed)
    assert [i.path.name for i in items] == ["medidor2.JPG"]
    assert any("1 foto(s) a verificar" in w for w in warnings)
    assert any("1 arquivo(s) na pasta Verificar" in w for w in warnings)


def test_unreadable_lot_is_skipped_with_a_warning(processed) -> None:
    other = processed / "21052026"
    other.mkdir()
    (other / "Controle_21052026.xlsx").write_bytes(b"planilha antiga ou corrompida")
    items, warnings = review.pending_queue(processed)
    assert len(items) == 2 and warnings == [
        "Lote 21052026: a planilha de controle não pôde ser lida e o lote foi pulado."]


def test_not_consumption_rows_leave_the_queue(processed) -> None:
    lot = processed / "20052026"
    control = lot / "Controle_20052026.xlsx"
    rows, executions = read_control(control)
    rows = [replace(r, function=wrong_function("103"), reason=Reason.WRONG_FUNCTION_DISPLAY,
                    status=Status.REJECTED_NOT_CONSUMPTION, reading=None,
                    review=Review.NOT_CONSUMPTION)
            if r.photo_name == "medidor1.jpg" else r for r in rows]
    write_control(control, rows, executions)
    items, _ = review.pending_queue(processed)  # gravação interrompida: completa a mudança
    assert [i.path.name for i in items] == ["medidor2.JPG"]
    assert (lot / "Rejeitadas" / "Função incorreta" / "medidor1.jpg").exists()


@pytest.mark.parametrize("mode", review.ENHANCEMENTS)
def test_item_view_with_each_enhancement(processed, mode) -> None:
    item = review.pending_queue(processed)[0][0]
    view = review.item_view(item, mode)
    assert view["image"].startswith("data:image/jpeg;base64,")
    assert view["crop_consumption"].startswith("data:image/jpeg;base64,")
    assert view["crop_serial"] is None  # o detector falso não tem número de série
    assert view["frames"] == [{"box": [10.0, 10.0, 40.0, 20.0], "kind": "consumo-digital",
                               "label": "Visor"}]
    assert (view["meter_type"], view["digital"], view["reason"]) == (
        "Digital", True, "Confiança baixa")
    assert (view["consumption_annotated"], view["serial_annotated"]) == ("10", "A1")
    assert view["consumption_ok"] is False and view["serial_ok"] is False


def test_enhancements_keep_the_size_and_never_touch_the_file(processed) -> None:
    item = review.pending_queue(processed)[0][0]
    before = item.path.read_bytes()
    with Image.open(item.path) as opened:
        image = opened.convert("RGB")
    for mode in review.ENHANCEMENTS:
        assert review.enhance(image, mode).size == image.size
    assert item.path.read_bytes() == before
    with pytest.raises(ValueError):
        review.enhance(image, "sépia")


def test_photo_without_record_shows_no_frames(processed) -> None:
    item = replace(review.pending_queue(processed)[0][0], record=None)
    view = review.item_view(item)
    assert view["frames"] == [] and view["crop_consumption"] is None
    assert view["consumption"] == "" and view["function"] == ""


def test_api_review_queue(processed) -> None:
    from meter_reader.ui.app import Api
    api = Api(fake_engine(processed.parent / "config"), processed)
    assert api.review_open() == {"count": 2, "warnings": [], "draft": 0}
    assert api.review_item(1)["photo"] == "medidor2.JPG"
    assert api.review_item(5) is None and api.review_item(0, "sépia") is None


# ---------------------------------------------------------------------
# Rascunho, gravação, histórico e impressão digital (T8.5b)
# ---------------------------------------------------------------------

import csv  # noqa: E402

from meter_reader import history  # noqa: E402
from meter_reader.contracts import Status  # noqa: E402
from meter_reader.detections import load_detections  # noqa: E402


def _history_rows(lot):
    path = lot / "Arquivos do sistema" / "Historico_20052026.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle, delimiter=";"))


def test_processing_records_fingerprints_and_a_history_line(processed) -> None:
    lot = processed / "20052026"
    records = load_detections(lot / "Arquivos do sistema" / "Deteccoes_20052026.json")
    assert all(len(r.sha256) == 64 for r in records.values())
    rows = _history_rows(lot)
    assert rows[0] == list(history.COLUMNS)
    assert rows[1][2] == "Processamento" and rows[1][12].startswith("completo: 4 imagens")


def test_altered_photo_is_detected(processed) -> None:
    item = review.pending_queue(processed)[0][0]
    assert review.is_altered(item) is False and review.item_view(item)["altered"] is False
    item.path.write_bytes(item.path.read_bytes() + b"\x00")  # alguém editou a foto
    assert review.is_altered(item) is True
    assert review.is_altered(replace(item, record=None)) is None


def test_entry_problems() -> None:
    assert review.Entry("0012", "A1", False, True).problems() == []
    assert review.Entry("", "A1", True, True).problems() == []  # função não é consumo
    assert len(review.Entry("12a", "", False, True).problems()) == 2


def test_draft_round_trip_and_discard(processed) -> None:
    items, _ = review.pending_queue(processed)
    review.save_entry(items[1], review.Entry("10", "A2", False, True))
    assert review.load_entries(items) == {1: review.Entry("10", "A2", False, True)}
    review.discard_drafts(items)
    assert review.load_entries(items) == {}


def test_commit_approves_moves_and_logs(processed) -> None:
    lot = processed / "20052026"
    items, _ = review.pending_queue(processed)
    entries = {0: review.Entry("0010", "A1", False, True),   # conferida
               1: review.Entry("20", "A2", False, False)}   # só olhada: não grava
    review.save_entry(items[0], entries[0])
    totals = review.commit(items, entries, now=datetime(2026, 11, 28, 14), user="analista")
    assert totals == {"approved": 1, "rejected": 0, "not_consumption": 0, "illegible": 0,
                      "confirmed": 0, "corrected": 0, "missing": 0}
    assert (lot / "Aprovadas" / "medidor1.jpg").exists()
    assert (lot / "Verificar" / "medidor2.JPG").exists()
    rows = {r.photo_name: r for r in read_control(lot / "Controle_20052026.xlsx")[0]}
    done = rows["medidor1.jpg"]
    assert (done.status, done.reason, done.review) == (Status.APPROVED, None, Review.VERIFIED)
    assert (done.meter_number, done.reading, done.function) == ("A1", 10, "03")
    assert rows["medidor2.JPG"].status is Status.NEEDS_REVIEW
    line = _history_rows(lot)[-1]
    assert line[:4] == ["2026-11-28 14:00:00", "analista", "Verificação", "medidor1.jpg"]
    assert line[4:6] == ["Necessita de verificação", "Processada com sucesso"]
    assert not (lot / "Arquivos do sistema" / "Rascunho_revisao_20052026.json").exists()
    assert [i.path.name for i in review.pending_queue(processed)[0]] == ["medidor2.JPG"]


def test_commit_not_consumption_rejects_the_photo(processed) -> None:
    lot = processed / "20052026"
    items, _ = review.pending_queue(processed)
    totals = review.commit(items, {0: review.Entry("", "A1", True, True)})
    assert (totals["rejected"], totals["not_consumption"]) == (1, 1)
    row = {r.photo_name: r for r in read_control(lot / "Controle_20052026.xlsx")[0]}["medidor1.jpg"]
    assert (row.status, row.reason, row.review, row.reading, row.meter_number) == (
        Status.REJECTED_NOT_CONSUMPTION, Reason.WRONG_FUNCTION_DISPLAY,
        Review.NOT_CONSUMPTION, None, "A1")
    assert (lot / "Rejeitadas" / "Função incorreta" / "medidor1.jpg").exists()
    assert [i.path.name for i in review.pending_queue(processed)[0]] == ["medidor2.JPG"]


def test_locked_sheet_changes_nothing(processed, monkeypatch) -> None:
    lot = processed / "20052026"
    items, _ = review.pending_queue(processed)
    before = (lot / "Controle_20052026.xlsx").read_bytes()

    def locked(src, dst):
        raise PermissionError

    monkeypatch.setattr("meter_reader.control_sheet.os.replace", locked)
    with pytest.raises(review.ReviewLockedError) as info:
        review.commit(items, {0: review.Entry("10", "A1", False, True)})
    assert info.value.file_name == "Controle_20052026.xlsx"
    assert (lot / "Controle_20052026.xlsx").read_bytes() == before
    assert (lot / "Verificar" / "medidor1.jpg").exists()


def test_api_save_entry_checks_fields_before_confirming(processed) -> None:
    from meter_reader.ui.app import Api
    api = Api(fake_engine(processed.parent / "config"), processed)
    api.review_open()
    bad = api.review_save_entry(0, "", "A1", False, True)
    assert bad["ok"] is False and "consumo" in bad["problems"][0]
    assert api.review_draft()["0"]["confirmed"] is False  # guardado, mas não conferido
    assert api.review_save_entry(0, "10", "a1", False, True)["ok"] is True
    assert api.review_open()["draft"] == 1
    assert api.review_commit() == {"status": "ok", "approved": 1, "rejected": 0,
                                   "not_consumption": 0, "illegible": 0, "confirmed": 0,
                                   "corrected": 0, "missing": 0}


def test_locked_history_changes_nothing(processed, monkeypatch) -> None:
    lot = processed / "20052026"
    items, _ = review.pending_queue(processed)
    log = lot / "Arquivos do sistema" / "Historico_20052026.csv"
    before = (lot / "Controle_20052026.xlsx").read_bytes()
    real_open = type(log).open

    def locked_open(self, mode="r", *args, **kwargs):
        if self.name == log.name and mode == "r+b":
            raise PermissionError
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(type(log), "open", locked_open)
    with pytest.raises(review.ReviewLockedError) as info:
        review.commit(items, {0: review.Entry("10", "A1", False, True)})
    assert info.value.file_name == "Historico_20052026.csv"
    assert (lot / "Controle_20052026.xlsx").read_bytes() == before  # a planilha não mudou


def test_interrupted_save_is_completed_on_the_next_one(processed, monkeypatch) -> None:
    lot = processed / "20052026"
    items, _ = review.pending_queue(processed)
    entry = {0: review.Entry("10", "A1", False, True)}
    import os

    class NoMove:
        """Só o review não consegue mover: a planilha e o histórico gravam normalmente."""

        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def replace(*args):
            raise OSError("queda no meio da movimentação")

    monkeypatch.setattr(review, "os", NoMove())
    with pytest.raises(OSError):
        review.commit(items, entry)  # planilha e histórico gravados; a foto não foi movida
    monkeypatch.undo()
    rows = {r.photo_name: r for r in read_control(lot / "Controle_20052026.xlsx")[0]}
    assert rows["medidor1.jpg"].status is Status.APPROVED  # gravada, mas ainda em Verificar
    assert (lot / "Verificar" / "medidor1.jpg").exists()
    assert review.commit(items, entry)["approved"] == 1
    assert (lot / "Aprovadas" / "medidor1.jpg").exists()
    assert sum(1 for r in _history_rows(lot) if r[2] == "Verificação") == 1  # sem duplicar


def test_opening_the_queue_finishes_an_interrupted_move(processed) -> None:
    lot = processed / "20052026"
    control = lot / "Controle_20052026.xlsx"
    rows, executions = read_control(control)
    rows = [replace(r, status=Status.APPROVED, reason=None, meter_number="A1", reading=10,
                    function="03", review=Review.VERIFIED)
            if r.photo_name == "medidor1.jpg" else r for r in rows]
    write_control(control, rows, executions)
    items, warnings = review.pending_queue(processed)
    assert [i.path.name for i in items] == ["medidor2.JPG"]
    assert (lot / "Aprovadas" / "medidor1.jpg").exists()
    assert warnings == ["Lote 20052026: 1 foto(s) conferida(s) numa gravação interrompida "
                        "foram movidas para a pasta do seu status."]


def test_illegible_consumption_goes_to_low_quality_keeping_the_number(processed) -> None:
    lot = processed / "20052026"
    items, _ = review.pending_queue(processed)
    entry = review.Entry("", "A1", False, True, illegible_consumption=True)
    assert entry.problems() == []
    totals = review.commit(items, {0: entry})
    assert (totals["illegible"], totals["rejected"]) == (1, 1)
    row = {r.photo_name: r for r in read_control(lot / "Controle_20052026.xlsx")[0]}["medidor1.jpg"]
    assert (row.status, row.reason, row.review, row.reading, row.meter_number) == (
        Status.REJECTED_LOW_QUALITY, Reason.ILLEGIBLE_MANUAL, Review.ILLEGIBLE, None, "A1")
    assert (lot / "Rejeitadas" / "Baixa qualidade" / "medidor1.jpg").exists()


def test_illegible_flags_survive_the_draft(processed) -> None:
    items, _ = review.pending_queue(processed)
    entry = review.Entry("12", "", False, False, illegible_serial=True)
    review.save_entry(items[0], entry)
    assert review.load_entries(items)[0] == entry
