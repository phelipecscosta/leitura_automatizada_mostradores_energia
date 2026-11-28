"""Estágio de leitura do pipeline (spec 2.5, itens 11, 13 e 14; ET6c, T6c.6).

Liga o detector ao leitor e aos validadores: abre a foto como no cache de treino
(sem a orientação EXIF, em RGB), recorta o display de consumo e o número de série
escolhidos pelo detector, com a margem da classe, lê com o comitê e entrega tudo à
tabela de decisão (meter_reader.validation). Substitui o leitor provisório (E70).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from meter_reader.contracts import ControlRow, ExtractionRow
from meter_reader.crops import crop_field
from meter_reader.detections import FieldRecord, PhotoRecord, as_box
from meter_reader.detector import DetectionResult
from meter_reader.reader_text import CONSUMPTION_CLASSES, FUNCTION_CLASSES
from meter_reader.validation import decide, field_flags, function_decision

DISPLAY_CLASS = {"digital": "display_digital", "ciclometrico": "display_ciclometrico"}
SERIAL = "numero_serie"


def _crop(image: Image.Image, box, field_class: str) -> Image.Image | None:
    """Recorte do campo; None se a caixa não tem área ou está fora da foto (campo
    tratado como não localizado)."""
    if box is None:
        return None
    try:
        return crop_field(image, box, field_class)
    except ValueError:
        return None


class ArtifactReader:
    """Leitor real: o comitê do artefato (meter_reader.reader_model) e os validadores."""

    def __init__(self, model, version: str):
        self.model = model      # ReaderModel ou equivalente (read, log_low, function_threshold)
        self.version = version  # vai para a aba Execução

    def read(self, path: Path, row: ExtractionRow, meter_type: str,
             detection: DetectionResult) -> ControlRow:
        return self.read_detailed(path, row, meter_type, detection)[0]

    def read_detailed(self, path: Path, row: ExtractionRow, meter_type: str,
                      detection: DetectionResult) -> tuple[ControlRow, PhotoRecord]:
        """A linha da planilha e o registro da foto para o painel de revisão (T8.2).
        O tipo do registro é preenchido pelo orquestrador, junto com o da linha."""
        path = Path(path)
        fields = detection.fields
        family = fields.family or meter_type
        display = serial = function = probs = None
        display_conf = serial_conf = None  # confiança calibrada, para o painel (T8.6)
        display_class = DISPLAY_CLASS[family] if fields.consumption is not None else None
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        if display_class is not None:
            crop = _crop(image, fields.consumption, display_class)
            if crop is not None:
                out = self.model.read([crop], display_class)[0]
                display, display_conf = out.field(), out.confidence
                if display_class == DISPLAY_CLASS["digital"]:
                    probs = out.function
                    function = function_decision(probs, self.model.function_threshold)
        crop = _crop(image, fields.serial, SERIAL)
        if crop is not None:
            serial_out = self.model.read([crop], SERIAL)[0]
            serial, serial_conf = serial_out.field(), serial_out.confidence
        out_row = decide(path.name, row, family, display, serial, function, self.model.log_low,
                         self.model.serial_log_low)
        flags = field_flags(row, family, display, serial, function, self.model.log_low)
        record = PhotoRecord(
            path.name, None,
            _field(fields.consumption, display_class, display, flags.consumption, display_conf),
            _field(fields.serial, SERIAL if fields.serial is not None else None, serial,
                   flags.serial, serial_conf),
            None if probs is None else max(FUNCTION_CLASSES, key=probs.get),
            None if probs is None else sum(probs[c] for c in CONSUMPTION_CLASSES),
            flags.function)
        return out_row, record


def _field(box, field_class: str | None, reading, ok: bool,
           confidence: float | None = None) -> FieldRecord:
    """Campo do registro: caixa, classe, leitura livre (se houve), selo e confiança."""
    return FieldRecord(as_box(box), field_class, None if reading is None else reading.text,
                       None if reading is None else float(reading.log_conf), ok,
                       None if confidence is None else float(confidence))
