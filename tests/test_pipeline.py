"""Testes do orquestrador, com triagem e detector falsos e imagens sintéticas (sem dados do cliente)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meter_reader.contracts import (REJECTION_NO_FIELD, TRIAGE_REJECTIONS, ControlRow,
                                    ExtractionBatch, ExtractionRow, Reason, Status)
from meter_reader.detector import DetectionResult
from meter_reader.fields import AMBIGUOUS_SAME_CLASS, FieldSelection
from meter_reader.pipeline import ProvisionalReading, process_images
from meter_reader.triage import TriageResult


def _noise_image(path: Path) -> Path:
    # Imagem com conteúdo (ruído): passa na integridade
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(path)
    return path


def _black_image(path: Path) -> Path:
    # Imagem vazia (preta): reprovada na integridade
    Image.new("RGB", (64, 48)).save(path)
    return path


def _batch(*names: str) -> ExtractionBatch:
    rows = tuple(ExtractionRow(("A1",), 10, None, n) for n in names)
    return ExtractionBatch(date(2026, 5, 20), rows)


def detection(passes=True, family="digital", ambiguity=None) -> DetectionResult:
    """Resultado de detector falso: uma caixa de display, com a família e a ambiguidade dadas."""
    box = np.array([[10, 10, 40, 20]], np.float32)
    fields = None
    if passes:
        consumption = None if ambiguity or family is None else box[0]
        fields = FieldSelection(family, consumption, None, ambiguity)
    return DetectionResult(box, np.array([0.9 if passes else 0.001], np.float32),
                           np.array([1 if family == "digital" else 2]), 0.9 if passes else 0.001,
                           passes, family if passes else None, fields)


class FakeTriage:
    """Triagem falsa: rejeita as fotos indicadas e registra quem foi chamado."""

    def __init__(self, rejected: dict[str, str] | None = None, meter_type: str = "digital"):
        self.rejected = rejected or {}
        self.meter_type = meter_type
        self.calls: list[str] = []

    def predict(self, path: Path) -> TriageResult:
        self.calls.append(path.name)
        dest = self.rejected.get(path.name)
        if dest is not None:
            return TriageResult((0, 0, 0, 0, 1), 1.0, TRIAGE_REJECTIONS[dest], None)
        return TriageResult((1, 0, 0, 0, 0), 0.0, None, self.meter_type)


class FakeDetector:
    """Detector falso: devolve o resultado indicado por foto (padrão: passa, digital)."""

    def __init__(self, results: dict[str, DetectionResult] | None = None):
        self.results = results or {}
        self.calls: list[str] = []

    def predict(self, path: Path) -> DetectionResult:
        self.calls.append(path.name)
        return self.results.get(path.name, detection())


class SpyReading(ProvisionalReading):
    """Provisório que registra a foto, o tipo e a detecção recebidos."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.detections: list[DetectionResult] = []

    def read(self, path, row, meter_type, detection):
        self.calls.append((path.name, meter_type))
        self.detections.append(detection)
        return super().read(path, row, meter_type, detection)


def _one(tmp_path, triage=None, detector=None, reader=None) -> ControlRow:
    img = _noise_image(tmp_path / "a.jpg")
    return process_images([img], _batch("a.jpg"), triage or FakeTriage(),
                          detector or FakeDetector(), reader or SpyReading())[0]


def test_each_stage_rejects_and_stops(tmp_path) -> None:
    black = _black_image(tmp_path / "preta.jpg")      # listada, mas vazia
    orphan = _noise_image(tmp_path / "orfa.jpg")      # íntegra, sem linha
    other = _noise_image(tmp_path / "poste.jpg")      # listada, triagem rejeita
    blank = _noise_image(tmp_path / "sem_campo.jpg")  # listada, segunda porta rejeita
    meter = _noise_image(tmp_path / "medidor.jpg")    # listada, segue
    triage, reading = FakeTriage({"poste.jpg": "outros"}), SpyReading()
    detector = FakeDetector({"sem_campo.jpg": detection(passes=False)})

    rows = process_images([black, orphan, other, blank, meter],
                          _batch("preta.jpg", "poste.jpg", "sem_campo.jpg", "medidor.jpg"),
                          triage, detector, reading)

    assert [r.status for r in rows] == [
        Status.REJECTED_CORRUPTED, Status.REJECTED_NOT_LISTED, Status.REJECTED_OTHER,
        Status.REJECTED_LOW_QUALITY, Status.NEEDS_REVIEW]
    # Cada etapa só vê as fotos que passaram pelas anteriores
    assert triage.calls == ["poste.jpg", "sem_campo.jpg", "medidor.jpg"]
    assert detector.calls == ["sem_campo.jpg", "medidor.jpg"]
    assert reading.calls == [("medidor.jpg", "digital")]


def test_corrupted_wins_over_orphan(tmp_path) -> None:
    # Vazia e órfã: o motivo gravado é o primeiro na ordem do pipeline
    row = process_images([_black_image(tmp_path / "x.jpg")], _batch("y.jpg"),
                         FakeTriage(), FakeDetector(), SpyReading())[0]
    assert row.reason is Reason.CORRUPTED


def test_unreadable_file_is_corrupted(tmp_path) -> None:
    bad = tmp_path / "quebrada.jpg"
    bad.write_bytes(b"isto nao e um jpeg")
    row = process_images([bad], _batch("quebrada.jpg"), FakeTriage(), FakeDetector(),
                         SpyReading())[0]
    assert row.status is Status.REJECTED_CORRUPTED


@pytest.mark.parametrize("dest", ["indeterminado", "multiplos", "outros"])
def test_triage_rejection_row(tmp_path, dest) -> None:
    row = _one(tmp_path, triage=FakeTriage({"a.jpg": dest}))
    assert row == ControlRow.rejected("a.jpg", TRIAGE_REJECTIONS[dest])


def test_second_gate_rejection_row(tmp_path) -> None:
    row = _one(tmp_path, detector=FakeDetector({"a.jpg": detection(passes=False)}))
    assert row == ControlRow.rejected("a.jpg", REJECTION_NO_FIELD)
    assert row.destination == ("Rejeitadas", "Baixa qualidade")


def test_type_mismatch_goes_to_review(tmp_path) -> None:
    row = _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"))  # detector: digital
    assert (row.status, row.reason) == (Status.NEEDS_REVIEW, Reason.TYPE_MISMATCH)


def test_type_mismatch_wins_over_kvarh_ambiguity(tmp_path) -> None:
    det = detection(family="ciclometrico", ambiguity=AMBIGUOUS_SAME_CLASS)
    row = _one(tmp_path, triage=FakeTriage(meter_type="digital"),
               detector=FakeDetector({"a.jpg": det}))
    assert row.reason is Reason.TYPE_MISMATCH


def test_kvarh_ambiguity_goes_to_review(tmp_path) -> None:
    reader = SpyReading()
    det = detection(family="ciclometrico", ambiguity=AMBIGUOUS_SAME_CLASS)
    row = _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"),
               detector=FakeDetector({"a.jpg": det}), reader=reader)
    assert (row.status, row.reason) == (Status.NEEDS_REVIEW, Reason.CONSUMPTION_NOT_IDENTIFIED)
    assert reader.calls == []  # o leitor não é chamado


def test_only_serial_number_reaches_the_reader(tmp_path) -> None:
    # Só número de série: sem comparação de tipo (B1); o caminho é do leitor (ET6)
    reader = SpyReading()
    row = _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"),
               detector=FakeDetector({"a.jpg": detection(family=None)}), reader=reader)
    assert reader.calls == [("a.jpg", "ciclometrico")] and row.reason is Reason.LOW_CONFIDENCE


def test_reader_receives_the_detection(tmp_path) -> None:
    reader, det = SpyReading(), detection(family="ciclometrico")
    _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"),
         detector=FakeDetector({"a.jpg": det}), reader=reader)
    assert reader.detections == [det]


def test_provisional_never_approves(tmp_path) -> None:
    row = _one(tmp_path, reader=ProvisionalReading())
    assert (row.status, row.reason, row.destination) == (
        Status.NEEDS_REVIEW, Reason.LOW_CONFIDENCE, ("Verificar",))


def test_approval_path_with_fake_reader(tmp_path) -> None:
    # O caminho de aprovação existe no contrato, mesmo sem uso no esqueleto
    class ApprovingReading:
        version = "falso"

        def read(self, path, row, meter_type, detection):
            return ControlRow(path.name, row.expected_meter_number, "03", row.reading,
                              Status.APPROVED, None)

    row = _one(tmp_path, reader=ApprovingReading())
    assert row.destination == ("Aprovadas",) and row.meter_number == "A1"


def test_reading_stage_cannot_return_another_photo(tmp_path) -> None:
    class WrongReading:
        version = "falso"

        def read(self, path, row, meter_type, detection):
            return ControlRow("outra.jpg", None, None, None,
                              Status.NEEDS_REVIEW, Reason.LOW_CONFIDENCE)

    with pytest.raises(ValueError, match="outra foto"):
        _one(tmp_path, reader=WrongReading())


# ---------------------------------------------------------------------
# Tipo do medidor (spec 2.5, item 1.2; E114)
# ---------------------------------------------------------------------

from meter_reader.contracts import MeterType  # noqa: E402


def test_rejections_before_the_detector_have_no_type(tmp_path) -> None:
    black = _black_image(tmp_path / "preta.jpg")
    orphan = _noise_image(tmp_path / "orfa.jpg")
    other = _noise_image(tmp_path / "poste.jpg")
    blank = _noise_image(tmp_path / "sem_campo.jpg")
    rows = process_images([black, orphan, other, blank],
                          _batch("preta.jpg", "poste.jpg", "sem_campo.jpg"),
                          FakeTriage({"poste.jpg": "outros"}),
                          FakeDetector({"sem_campo.jpg": detection(passes=False)}), SpyReading())
    assert [r.meter_type for r in rows] == [None, None, None, None]


def test_type_comes_from_the_detector_when_it_decides(tmp_path) -> None:
    # Tipo divergente: vale o do detector (E114)
    row = _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"))  # detector: digital
    assert row.reason is Reason.TYPE_MISMATCH and row.meter_type is MeterType.DIGITAL


def test_type_falls_back_to_the_triage_without_a_display(tmp_path) -> None:
    # Só número de série: o detector não dá a família, vale a triagem
    row = _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"),
               detector=FakeDetector({"a.jpg": detection(family=None)}))
    assert row.meter_type is MeterType.CYCLOMETRIC


def test_reader_rows_receive_the_type(tmp_path) -> None:
    det = detection(family="ciclometrico", ambiguity=AMBIGUOUS_SAME_CLASS)
    ambiguous = _one(tmp_path, triage=FakeTriage(meter_type="ciclometrico"),
                     detector=FakeDetector({"a.jpg": det}))
    assert ambiguous.meter_type is MeterType.CYCLOMETRIC
    assert _one(tmp_path).meter_type is MeterType.DIGITAL


# ---------------------------------------------------------------------
# Registro das detecções para o painel de revisão (T8.2)
# ---------------------------------------------------------------------


def test_records_only_for_photos_past_the_gate(tmp_path) -> None:
    other = _noise_image(tmp_path / "poste.jpg")
    blank = _noise_image(tmp_path / "sem_campo.jpg")
    meter = _noise_image(tmp_path / "medidor.jpg")
    records = []
    process_images([other, blank, meter], _batch("poste.jpg", "sem_campo.jpg", "medidor.jpg"),
                   FakeTriage({"poste.jpg": "outros"}),
                   FakeDetector({"sem_campo.jpg": detection(passes=False)}), SpyReading(),
                   records)
    assert [r.photo for r in records] == ["medidor.jpg"]
    # Leitor sem read_detailed: só as caixas, a revisar, com o tipo da linha
    record = records[0]
    assert record.meter_type == "Digital"
    assert record.consumption.box == (10.0, 10.0, 40.0, 20.0)
    assert record.consumption.field_class == "display_digital"
    assert record.consumption.ok is False and record.consumption.text is None


def test_record_of_a_detector_decision_has_no_readings(tmp_path) -> None:
    records = []
    img = _noise_image(tmp_path / "a.jpg")
    process_images([img], _batch("a.jpg"), FakeTriage(meter_type="ciclometrico"),
                   FakeDetector(), SpyReading(), records)  # tipo divergente
    assert records[0].meter_type == "Digital" and records[0].consumption.text is None


def test_detailed_reader_record_is_used(tmp_path) -> None:
    from meter_reader.detections import FieldRecord, PhotoRecord

    class DetailedReading(ProvisionalReading):
        def read_detailed(self, path, row, meter_type, detection):
            field = FieldRecord(None, None, "10", -0.1, True)
            return (self.read(path, row, meter_type, detection),
                    PhotoRecord(path.name, None, field, field))

    records = []
    img = _noise_image(tmp_path / "a.jpg")
    process_images([img], _batch("a.jpg"), FakeTriage(), FakeDetector(), DetailedReading(),
                   records)
    assert records[0].consumption.text == "10" and records[0].meter_type == "Digital"


# ---------------------------------------------------------------------
# Parâmetros: filtro depois da triagem e validador 13.4 (T8.3)
# ---------------------------------------------------------------------

from meter_reader.parameters import MeterParameters, ParametersTable  # noqa: E402


class ApprovingReading(SpyReading):
    """Aprova sempre, com a leitura do CSV."""

    def read(self, path, row, meter_type, detection):
        self.calls.append((path.name, meter_type))
        return ControlRow(path.name, row.expected_meter_number, "03", row.reading,
                          Status.APPROVED, None)


def test_meter_outside_parameters_is_not_processed_before_the_detector(tmp_path) -> None:
    detector = FakeDetector()
    table = ParametersTable("p.xlsx", {"ZZ": MeterParameters("B", 0, 99)})
    row = _one(tmp_path, detector=detector, reader=ApprovingReading())
    assert row.status is Status.APPROVED  # sem planilha, segue
    img = _noise_image(tmp_path / "b.jpg")
    out = process_images([img], _batch("b.jpg"), FakeTriage(), detector, ApprovingReading(),
                         parameters=table)[0]
    assert (out.status, out.reason, out.destination) == (
        Status.NOT_PROCESSED, Reason.NOT_IN_PARAMETERS, None)
    assert out.meter_type is MeterType.DIGITAL
    assert detector.calls == ["a.jpg"]  # a foto filtrada não chega ao detector


def test_parameters_validator_after_the_reader(tmp_path) -> None:
    img = _noise_image(tmp_path / "a.jpg")
    critical = ParametersTable("p.xlsx", {"A1": MeterParameters("A", 0, 99)})
    out = process_images([img], _batch("a.jpg"), FakeTriage(), FakeDetector(),
                         ApprovingReading(), parameters=critical)[0]
    assert (out.status, out.reason, out.reading) == (Status.NEEDS_REVIEW,
                                                     Reason.HIGH_CRITICALITY, 10)
    narrow = ParametersTable("p.xlsx", {"A1": MeterParameters("B", 11, 99)})
    out = process_images([img], _batch("a.jpg"), FakeTriage(), FakeDetector(),
                         ApprovingReading(), parameters=narrow)[0]
    assert out.reason is Reason.OUT_OF_PARAMETERS
