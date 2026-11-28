"""Janela com motor falso e lote sintético, para desenvolver e testar a interface (ET8).

Nenhuma foto do cliente: as imagens de "medidores" são desenhadas na hora, com um
display e um número de série inventados, e o BaseExtracao é gerado junto. Os prints
desta janela podem ser enviados sem expor dados do cliente.

Uso:
    python scripts/dev_ui.py                 # abre a janela; cria o lote se faltar
    python scripts/dev_ui.py --novo          # apaga tudo e recria o lote
    python scripts/dev_ui.py --atraso 0.3    # segundos por foto (simula um lote lento)
    python scripts/dev_ui.py --depurar       # abre as ferramentas do WebView2

Pastas, em %TEMP%\\leitura_medidores_dev: fotos (o lote a analisar), saida (as
"Imagens processadas") e config (a calibração do motor falso).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from meter_reader.contracts import (TRIAGE_REJECTIONS, ControlRow, Reason, Status,
                                    meter_type_of)
from meter_reader.detections import FieldRecord, PhotoRecord
from meter_reader.detector import DetectionResult
from meter_reader.fields import FieldSelection
from meter_reader.service import Engine, Stages
from meter_reader.triage import TriageResult
from meter_reader.ui.app import Api, run

ROOT = Path(tempfile.gettempdir()) / "leitura_medidores_dev"
BASE_NAME = "BaseExtracao_01012000_Dia.csv"
HEADER = "Numero do medidor;Posicao do medidor lida;Nota de Leitura Atual;Foto do medidor"
DISPLAY_BOX = (120.0, 110.0, 360.0, 180.0)
SERIAL_BOX = (150.0, 240.0, 330.0, 270.0)


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def draw_meter(path: Path, reading: str, serial: str, digital: bool, seed: int) -> None:
    """Uma foto sintética de 480 × 360: corpo, display e número de série."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 12, (360, 480, 3))
    base = np.full((360, 480, 3), 170 + 20 * (seed % 3), dtype=np.float32)
    image = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((90, 70, 390, 300), 24, fill=(225, 228, 224))
    draw.rectangle(DISPLAY_BOX, fill=(150, 170, 140) if digital else (30, 30, 30))
    text_color = (20, 30, 20) if digital else (240, 240, 240)
    draw.text((135, 122), reading, font=_font(40), fill=text_color)
    if digital:
        draw.text((125, 112), "03", font=_font(14), fill=text_color)
    draw.text(SERIAL_BOX[:2], serial, font=_font(22), fill=(20, 20, 20))
    image.save(path, quality=92)


def create_lot(folder: Path, count: int) -> None:
    """Lote sintético: medidores, alguns "postes" (outros) e uma órfã."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for i in range(1, count + 1):
        serial = f"{100000 + 37 * i:08d}"
        reading = str(1000 + 91 * i)
        name = f"poste_{i:03d}.jpg" if i % 9 == 0 else f"medidor_{i:03d}.jpg"
        draw_meter(folder / name, reading.zfill(6), serial, digital=i % 4 != 0, seed=i)
        lines.append(f"{serial};{reading};NA;{name}")
    draw_meter(folder / "orfa_999.jpg", "000000", "00000000", True, 999)
    (folder / BASE_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _kind(name: str) -> int:
    return zlib.crc32(name.encode()) % 5  # sorteio estável por foto


class DevTriage:
    def __init__(self, delay: float):
        self.delay = delay

    def predict(self, path: Path) -> TriageResult:
        time.sleep(self.delay / 3)
        if Path(path).name.startswith("poste"):
            return TriageResult((0, 0, 0, 0, 1), 1.0, TRIAGE_REJECTIONS["outros"], None)
        number = int(Path(path).stem.split("_")[1])
        return TriageResult((1, 0, 0, 0, 0), 0.0, None,
                            "ciclometrico" if number % 4 == 0 else "digital")


class DevDetector:
    def __init__(self, delay: float):
        self.delay = delay

    def predict(self, path: Path) -> DetectionResult:
        time.sleep(self.delay / 3)
        number = int(Path(path).stem.split("_")[1])
        family = "ciclometrico" if number % 4 == 0 else "digital"
        boxes = np.array([DISPLAY_BOX, SERIAL_BOX], np.float32)
        labels = np.array([1 if family == "digital" else 2, 4])
        return DetectionResult(boxes, np.array([0.9, 0.8], np.float32), labels, 0.9, True,
                               family, FieldSelection(family, boxes[0], boxes[1]))


class DevReader:
    """Leitor falso: aprova, diverge na leitura ou não acha o número, por sorteio estável."""

    version = "falso"

    def __init__(self, delay: float):
        self.delay = delay

    def read(self, path, row, meter_type, detection) -> ControlRow:
        return self.read_detailed(path, row, meter_type, detection)[0]

    def read_detailed(self, path, row, meter_type, detection):
        time.sleep(self.delay / 3)
        name, kind = Path(path).name, _kind(Path(path).name)
        family = detection.fields.family
        display_class = "display_digital" if family == "digital" else "display_ciclometrico"
        reading = row.reading + (7 if kind == 1 else 0)
        serial = None if kind == 2 else row.expected_meter_number
        consumption_ok, serial_ok = kind != 1, kind != 2
        function = "03" if family == "digital" else None
        confidence = 0.70 + (zlib.crc32(name.encode()) % 30) / 100  # varia por foto (T8.6)
        if kind in (0, 3, 4):
            out = ControlRow(name, row.expected_meter_number, function, row.reading,
                             Status.APPROVED, None)
        else:
            reason = Reason.READING_MISMATCH if kind == 1 else Reason.METER_NUMBER_NOT_FOUND
            out = ControlRow(name, serial, function, reading, Status.NEEDS_REVIEW, reason)
        record = PhotoRecord(
            name, None,
            FieldRecord(DISPLAY_BOX, display_class, str(reading).zfill(6), -0.2, consumption_ok,
                        confidence),
            FieldRecord(SERIAL_BOX, "numero_serie", serial or "", -0.3, serial_ok),
            "03" if family == "digital" else None, 0.95 if family == "digital" else None,
            True if family == "digital" else None)
        return out, record


def dev_engine(delay: float, config: Path) -> Engine:
    def load(device: str) -> Stages:
        return Stages(DevTriage(delay), DevDetector(delay), DevReader(delay))

    return Engine(load, "triagem falsa; detector falso", gpu=lambda: None,
                  directory=lambda: config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fotos", type=int, default=30, help="Fotos do lote sintético.")
    parser.add_argument("--atraso", type=float, default=0.15, help="Segundos por foto.")
    parser.add_argument("--novo", action="store_true", help="Apaga e recria o lote.")
    parser.add_argument("--depurar", action="store_true")
    args = parser.parse_args()
    if args.novo and ROOT.exists():
        shutil.rmtree(ROOT)
    photos, output, config = ROOT / "fotos", ROOT / "saida", ROOT / "config"
    if not any(photos.glob("*.jpg")):
        create_lot(photos, args.fotos)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Lote sintético: {photos}\nSaída: {output}")
    # A última pasta usada e o logo do cliente ficam na pasta de configuração real, que o
    # --novo não apaga; só o desempenho calibrado fica no lote sintético
    run(Api(dev_engine(args.atraso, config), output), debug=args.depurar)


if __name__ == "__main__":
    main()
