"""Testes do registro das detecções do lote (G-a′; T8.2), com dados sintéticos."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pytest

from meter_reader import detections as dt

A = dt.PhotoRecord("a.jpg", "Digital",
                   dt.FieldRecord((10.0, 10.0, 60.0, 30.0), "display_digital", "0012345", -0.2,
                                  True),
                   dt.FieldRecord((5.0, 40.0, 50.0, 50.0), "numero_serie", "A123", -0.1, False),
                   "03", 0.93, True)
B = dt.PhotoRecord("b.jpg", "Ciclométrico", dt.empty_field(), dt.empty_field())


def test_file_name_uses_batch_date() -> None:
    assert dt.detections_file_name(date(2026, 5, 20)) == "Deteccoes_20052026.json"


def test_round_trip(tmp_path) -> None:
    path = tmp_path / "sistema" / "d.json"
    dt.save_detections(path, [A, B], ["a.jpg", "b.jpg"])
    assert dt.load_detections(path) == {"a.jpg": A, "b.jpg": B}


def test_missing_file_is_empty(tmp_path) -> None:
    assert dt.load_detections(tmp_path / "nao_existe.json") == {}


def test_complementary_replaces_and_drops_reprocessed_photos(tmp_path) -> None:
    path = tmp_path / "d.json"
    dt.save_detections(path, [A, B], ["a.jpg", "b.jpg"])
    new_a = dt.PhotoRecord("a.jpg", "Digital", dt.empty_field(), dt.empty_field())
    # a.jpg reprocessada com registro novo; b.jpg reprocessada e agora rejeitada antes da porta
    merged = dt.save_detections(path, [new_a], ["a.jpg", "b.jpg", "c.jpg"])
    assert merged == {"a.jpg": new_a}
    assert dt.load_detections(path) == {"a.jpg": new_a}


def test_photos_not_reprocessed_stay_intact(tmp_path) -> None:
    path = tmp_path / "d.json"
    dt.save_detections(path, [A, B], ["a.jpg", "b.jpg"])
    dt.save_detections(path, [], ["c.jpg"])
    assert dt.load_detections(path) == {"a.jpg": A, "b.jpg": B}


def test_box_is_rounded_and_accepts_arrays() -> None:
    assert dt.as_box(np.array([1.234, 2.0, 3.06, 4.0], np.float32)) == (1.2, 2.0, 3.1, 4.0)
    assert dt.as_box(None) is None


def test_empty_field_is_always_to_review() -> None:
    field = dt.empty_field(np.array([1, 2, 3, 4]), "numero_serie")
    assert field.ok is False and field.text is None and field.box == (1.0, 2.0, 3.0, 4.0)


@pytest.mark.parametrize("content", ["{", json.dumps({"formato": 99, "fotos": {}}),
                                     json.dumps({"formato": 1, "fotos": {"a.jpg": {}}})])
def test_invalid_file_message_shows_no_values(tmp_path, content) -> None:
    path = tmp_path / "d.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(dt.DetectionsFileError) as info:
        dt.load_detections(path)
    assert "a.jpg" not in str(info.value)


def test_write_is_atomic_and_leaves_no_temporary(tmp_path) -> None:
    path = tmp_path / "d.json"
    dt.save_detections(path, [A], ["a.jpg"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.json"]
    assert json.loads(path.read_text(encoding="utf-8"))["formato"] == dt.FORMAT
