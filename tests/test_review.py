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
    control = processed / "20052026" / "Controle_20052026.xlsx"
    rows, executions = read_control(control)
    rows = [replace(r, function=wrong_function("103"), reason=Reason.WRONG_FUNCTION,
                    reading=None, review=Review.NOT_CONSUMPTION)
            if r.photo_name == "medidor1.jpg" else r for r in rows]
    write_control(control, rows, executions)
    items, _ = review.pending_queue(processed)
    assert [i.path.name for i in items] == ["medidor2.JPG"]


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
    assert api.review_open() == {"count": 2, "warnings": []}
    assert api.review_item(1)["photo"] == "medidor2.JPG"
    assert api.review_item(5) is None and api.review_item(0, "sépia") is None
