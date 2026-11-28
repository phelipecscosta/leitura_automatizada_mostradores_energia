"""Painel de revisão: fila de pendências e imagens para a janela (ET8, T8.5a).

Fila (spec 2.4, ação 2.3; spec 12.1 e 12.2): em cada lote de "Imagens processadas", as
linhas "Necessita de verificação" cuja foto está de fato na pasta "Verificar", na ordem
da planilha; os lotes, em ordem de data. Ficam de fora as linhas já marcadas
"Verificada - função não é consumo" (D8′). Um lote com planilha ilegível é pulado com um
aviso, e as divergências entre a planilha e a pasta são contadas e avisadas.

Imagens: a foto inteira, as molduras das caixas escolhidas e os recortes do consumo e
do número de série, com a mesma margem do leitor (meter_reader.crops), a partir do
registro das detecções (G-a′). Os realces valem só para a exibição; o arquivo da foto
nunca é alterado (spec 2.4, item 10).

[Dados sensíveis] Tudo aqui lê fotos e valores do cliente e só os entrega à janela local.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from meter_reader import folders
from meter_reader.contracts import ControlRow, ExtractionRow, MeterType, Reason, Review, Status
from meter_reader.control_sheet import ControlFileError, control_file_name, read_control
from meter_reader.crops import crop_box
from meter_reader.detections import (DetectionsFileError, PhotoRecord, detections_file_name,
                                     load_detections)
from meter_reader.extraction import ExtractionFileError, read_extraction
from meter_reader.pairing import index_by_photo
from meter_reader.preprocess import AUTOCONTRAST_CUTOFF

ENHANCEMENTS = ("original", "autocontraste", "clahe", "negativo")
ENHANCEMENT_LABELS = {"original": "Original", "autocontraste": "Autocontraste",
                      "clahe": "Equalização adaptativa (CLAHE)", "negativo": "Negativo"}
_DATE_FORMAT = "%d%m%Y"

# Classes de display -> cor da moldura na janela (pedido do autor, ET8)
FRAME_KINDS = {"display_ciclometrico": "consumo-ciclometrico",
               "display_digital": "consumo-digital", "numero_serie": "serie"}
FRAME_LABELS = {"consumo-ciclometrico": "Visor", "consumo-digital": "Visor", "serie": "Série"}
FUNCTION_LABELS = {"vazio": "sem código", "outro": "outro código"}


@dataclass(frozen=True)
class ReviewItem:
    """Uma foto da fila: o lote, a linha da planilha, os valores anotados e as detecções."""

    lot: str                       # DDMMAAAA
    path: Path                     # foto na pasta "Verificar"
    row: ControlRow
    annotated: ExtractionRow | None  # linha do BaseExtracao (cópia em Arquivos do sistema)
    record: PhotoRecord | None     # registro das detecções; None em lotes antigos


def _lot_dirs(output_root: Path) -> list[Path]:
    """Pastas de lote (DDMMAAAA), em ordem de data."""
    lots = []
    for path in Path(output_root).iterdir() if Path(output_root).is_dir() else []:
        try:
            lots.append((datetime.strptime(path.name, _DATE_FORMAT), path))
        except ValueError:
            continue
    return [p for _, p in sorted(lots)]


def _annotated_index(lot_dir: Path) -> dict[str, ExtractionRow]:
    system = folders.system_dir(lot_dir)
    copies = sorted(system.glob("BaseExtracao_*.csv")) if system.is_dir() else []
    if not copies:
        return {}
    return index_by_photo(read_extraction(copies[-1]))


def pending_queue(output_root: Path) -> tuple[list[ReviewItem], list[str]]:
    """Fotos a verificar em todos os lotes, e os avisos para a janela."""
    items: list[ReviewItem] = []
    warnings: list[str] = []
    for lot_dir in _lot_dirs(output_root):
        lot = lot_dir.name
        batch_date = datetime.strptime(lot, _DATE_FORMAT).date()
        control = lot_dir / control_file_name(batch_date)
        if not control.exists():
            continue
        try:
            rows, _ = read_control(control)
        except ControlFileError:
            warnings.append(f"Lote {lot}: a planilha de controle não pôde ser lida e o lote "
                            "foi pulado.")
            continue
        try:
            annotated = _annotated_index(lot_dir)
            records = load_detections(folders.system_dir(lot_dir)
                                      / detections_file_name(batch_date))
        except (ExtractionFileError, DetectionsFileError):
            annotated, records = {}, {}
            warnings.append(f"Lote {lot}: os arquivos do sistema não puderam ser lidos; as "
                            "fotos aparecem sem os valores anotados e sem as molduras.")
        review_dir = lot_dir / "Verificar"
        present = {p.name for p in review_dir.iterdir()} if review_dir.is_dir() else set()
        pending = [r for r in rows if r.status is Status.NEEDS_REVIEW
                   and r.review is not Review.NOT_CONSUMPTION]
        missing = sum(1 for r in pending if r.photo_name not in present)
        if missing:
            warnings.append(f"Lote {lot}: {missing} foto(s) a verificar na planilha não estão "
                            "na pasta Verificar e ficaram fora da fila.")
        listed = {r.photo_name for r in rows if r.status is Status.NEEDS_REVIEW}
        extra = sum(1 for name in present if name not in listed)
        if extra:
            warnings.append(f"Lote {lot}: {extra} arquivo(s) na pasta Verificar não estão como "
                            "\"Necessita de verificação\" na planilha.")
        items.extend(ReviewItem(lot, review_dir / r.photo_name, r, annotated.get(r.photo_name),
                                records.get(r.photo_name))
                     for r in pending if r.photo_name in present)
    return items, warnings


# ---------------------------------------------------------------------
# Realces e imagens para a janela
# ---------------------------------------------------------------------


def enhance(image: Image.Image, mode: str) -> Image.Image:
    """Realce de exibição: original, autocontraste, CLAHE (no brilho) ou negativo."""
    if mode == "original":
        return image
    if mode == "autocontraste":
        return ImageOps.autocontrast(image, cutoff=AUTOCONTRAST_CUTOFF)
    if mode == "negativo":
        return ImageOps.invert(image)
    if mode == "clahe":
        import cv2
        import numpy as np
        lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    raise ValueError("Realce desconhecido.")


def data_url(image: Image.Image) -> str:
    """Imagem em JPEG dentro de um data URL, para a página (sem servidor de arquivos)."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _crop(image: Image.Image, field) -> str | None:
    if field is None or field.box is None or field.field_class is None:
        return None
    try:
        return data_url(image.crop(crop_box(field.box, field.field_class, *image.size)))
    except ValueError:  # caixa sem área ou fora da foto
        return None


def _frame(field) -> dict | None:
    if field is None or field.box is None or field.field_class not in FRAME_KINDS:
        return None
    kind = FRAME_KINDS[field.field_class]
    return {"box": list(field.box), "kind": kind, "label": FRAME_LABELS[kind]}


def _function_text(record: PhotoRecord | None) -> str:
    if record is None or record.function_class is None:
        return ""
    code = record.function_class
    return FUNCTION_LABELS.get(code, code)


def item_view(item: ReviewItem, mode: str = "original") -> dict:
    """Tudo o que a janela mostra de uma foto, com o realce pedido."""
    with Image.open(item.path) as opened:  # sem a orientação EXIF, como o detector
        image = opened.convert("RGB")
    shown = enhance(image, mode)
    record, row = item.record, item.row
    consumption = record.consumption if record else None
    serial = record.serial if record else None
    digital = row.meter_type is MeterType.DIGITAL
    return {
        "lot": item.lot, "photo": item.path.name, "width": image.width, "height": image.height,
        "image": data_url(shown), "mode": mode, "mode_label": ENHANCEMENT_LABELS[mode],
        "frames": [f for f in (_frame(consumption), _frame(serial)) if f],
        "crop_consumption": _crop(shown, consumption),
        "crop_serial": _crop(shown, serial),
        "meter_type": "N.A." if row.meter_type is None else str(row.meter_type),
        "digital": digital,
        "reason": "" if row.reason is None else str(row.reason),
        "function_cause": row.reason is Reason.WRONG_FUNCTION,
        "function": _function_text(record),
        "consumption": (consumption.text or "") if consumption else "",
        "consumption_ok": bool(consumption and consumption.ok),
        "consumption_annotated": "" if item.annotated is None else str(item.annotated.reading),
        "serial": (serial.text or "") if serial else "",
        "serial_ok": bool(serial and serial.ok),
        "serial_annotated": ("" if item.annotated is None
                             else item.annotated.expected_meter_number),
    }
