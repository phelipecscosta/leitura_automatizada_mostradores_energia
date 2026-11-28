"""Estágios e motor falsos para os testes do serviço, do comando e da janela.

Sem modelos e sem dados do cliente: imagens de ruído geradas na hora.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from meter_reader.contracts import TRIAGE_REJECTIONS
from meter_reader.detector import DetectionResult
from meter_reader.fields import FieldSelection
from meter_reader.pipeline import ProvisionalReading
from meter_reader.service import Engine, Stages
from meter_reader.triage import TriageResult

BASE_NAME = "BaseExtracao_20052026_Dia.csv"
HEADER = "Numero do medidor;Posicao do medidor lida;Nota de Leitura Atual;Foto do medidor"


class FakeTriage:
    """Rejeita como "outros" as fotos cujo nome começa com "poste"."""

    def predict(self, path: Path) -> TriageResult:
        if Path(path).name.startswith("poste"):
            return TriageResult((0, 0, 0, 0, 1), 1.0, TRIAGE_REJECTIONS["outros"], None)
        return TriageResult((1, 0, 0, 0, 0), 0.0, None, "digital")


class FakeDetector:
    """Passa todas as fotos, com um display digital (o tipo da FakeTriage)."""

    def predict(self, path: Path) -> DetectionResult:
        box = np.array([[10, 10, 40, 20]], np.float32)
        return DetectionResult(box, np.array([0.9], np.float32), np.array([1]), 0.9, True,
                               "digital", FieldSelection("digital", box[0], None))


class FakeReaderModel:
    """Lê "10" no display e devolve a função 03; o FakeDetector não tem número de série."""

    log_low, function_threshold, serial_log_low = -1.6, 0.7258, -1.7

    def read(self, crops, field_class):
        from meter_reader.reader_model import ReaderOutput
        from meter_reader.reader_text import FUNCTION_CLASSES
        f = {c: float(c == "03") for c in FUNCTION_CLASSES}
        return [ReaderOutput("10", -0.1, 0.9, f, False)]


def fake_stages(device: str = "cpu") -> Stages:
    return Stages(FakeTriage(), FakeDetector(), ProvisionalReading())


def fake_engine(directory: Path, gpu: str | None = None, load=None) -> Engine:
    return Engine(load or fake_stages, "triagem C4 teste; detector teste",
                  gpu=lambda: gpu, directory=lambda: directory)


def noise_image(path: Path) -> Path:
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(path)
    return path


def make_lot(tmp_path: Path) -> tuple[Path, Path]:
    """Pasta de fotos com BaseExtracao e raiz de saída vazia."""
    photos, out = tmp_path / "fotos", tmp_path / "saida"
    photos.mkdir()
    out.mkdir()
    for name in ("medidor1.jpg", "medidor2.JPG", "poste.jpg", "orfa.jpg"):
        noise_image(photos / name)
    (photos / BASE_NAME).write_text(
        "\n".join([HEADER, "A1;10;NA;medidor1.jpg", "A2;20;NA;medidor2.JPG",
                   "A3;30;NA;poste.jpg", "A4;40;NA;nova.jpg"]) + "\n", encoding="utf-8")
    return photos, out
