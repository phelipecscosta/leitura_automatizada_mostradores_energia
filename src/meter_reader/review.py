"""Painel de revisão: fila, imagens, rascunho e gravação (ET8, T8.5a, T8.5b e T8.6).

Fila (spec 2.4, ação 2.3; spec 12.1 e 12.2): em cada lote de "Imagens processadas", as
linhas "Necessita de verificação" cuja foto está de fato na pasta "Verificar", na ordem
da planilha; os lotes, em ordem de data. Ficam de fora as linhas já marcadas
"Verificada - função não é consumo" (D8′). Um lote com planilha ilegível é pulado com um
aviso, e as divergências entre a planilha e a pasta são contadas e avisadas.

Imagens: a foto inteira, as molduras das caixas escolhidas e os recortes do consumo e
do número de série, com a mesma margem do leitor (meter_reader.crops), a partir do
registro das detecções (G-a′). Os realces valem só para a exibição; o arquivo da foto
nunca é alterado (spec 2.4, item 10).

Rascunho (T-b′): cada conferência vai para Rascunho_revisao_DDMMAAAA.json, em "Arquivos
do sistema", e só o "Salvar e encerrar" grava a planilha, o histórico e move as fotos.

Auditoria (spec 2.4, ação 9; T8.6): o mesmo painel, sobre todas as aprovadas de um lote
(S-a, Q-b′), inclusive as já auditadas, que podem ser auditadas de novo. Primeiro as
aprovadas automaticamente, em ordem crescente de confiança da foto; depois as aprovadas
numa verificação manual, na ordem da planilha, como na verificação. Rascunho próprio
(Rascunho_auditoria_DDMMAAAA.json), para não se misturar com o da verificação.

"Função da imagem não é consumo" (F-b): a foto vai para Rejeitadas\Função incorreta, com
o status "Rejeitada - Função não é consumo" e o motivo "Função incorreta no visor".

[Dados sensíveis] Tudo aqui lê fotos e valores do cliente e só os entrega à janela local.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from meter_reader import folders, history
from meter_reader.contracts import (FUNCTION_OK, ControlRow, ExtractionRow, MeterType, Reason,
                                    Review, Status, wrong_function)
from meter_reader.control_sheet import (ControlFileError, control_file_name, read_control,
                                        write_control)
from meter_reader.crops import crop_box
from meter_reader.detections import (DetectionsFileError, PhotoRecord, detections_file_name,
                                     fingerprint, load_detections)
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
    audit: bool = False            # True: foto aprovada, na fila da auditoria (T8.6)
    manual: bool = False           # aprovada numa verificação manual (histórico)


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
        # Gravação interrompida antes de mover: a planilha já tem a conferência e a foto
        # ficou em Verificar. Completa a movimentação.
        stranded = [r for r in rows if r.status is not Status.NEEDS_REVIEW
                    and r.review is not None and r.destination is not None
                    and r.photo_name in present]
        for row in stranded:
            target = lot_dir.joinpath(*row.destination)
            target.mkdir(parents=True, exist_ok=True)
            os.replace(review_dir / row.photo_name, target / row.photo_name)
            present.discard(row.photo_name)
        if stranded:
            warnings.append(f"Lote {lot}: {len(stranded)} foto(s) conferida(s) numa gravação "
                            "interrompida foram movidas para a pasta do seu status.")
        pending = [r for r in rows if r.status is Status.NEEDS_REVIEW]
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


AUDITED = frozenset({Review.AUDIT_CONFIRMED, Review.AUDIT_CORRECTED})


def photo_confidence(record: PhotoRecord | None, meter_type: MeterType | None) -> float | None:
    """Confiança da foto: a menor entre a do consumo e, no digital, a da função de consumo.

    O número de série fica de fora: o valor aprovado é o do BaseExtracao, que o leitor só
    confirma (spec 13.1). A confiança do consumo é a calibrada (spec 11); nos lotes
    anteriores à T8.6, a sem temperatura. None: sem registro ou sem leitura.
    """
    if record is None or record.consumption.text is None:
        return None
    field = record.consumption
    if field.confidence is not None:
        value = field.confidence
    elif field.log_conf is not None:
        value = math.exp(field.log_conf)
    else:
        return None
    if meter_type is MeterType.DIGITAL and record.function_p_consumption is not None:
        value = min(value, record.function_p_consumption)
    return max(0.0, min(1.0, value))


def _approved_present(lot_dir: Path) -> set[str]:
    folder = lot_dir / "Aprovadas"
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def _approved_rows(lot_dir: Path) -> list[ControlRow] | None:
    try:
        rows, _ = read_control(lot_dir / control_file_name(_lot_date(lot_dir.name)))
    except ControlFileError:
        return None
    return [r for r in rows if r.status is Status.APPROVED]


def audit_lots(output_root: Path) -> list[dict]:
    """Lotes com fotos aprovadas em Aprovadas, em ordem de data: quantas e quantas já
    auditadas."""
    lots = []
    for lot_dir in _lot_dirs(output_root):
        if not (lot_dir / control_file_name(_lot_date(lot_dir.name))).exists():
            continue
        rows = _approved_rows(lot_dir)
        if rows is None:
            continue
        present = _approved_present(lot_dir)
        rows = [r for r in rows if r.photo_name in present]
        if rows:
            lots.append({"lot": lot_dir.name, "count": len(rows),
                         "audited": sum(1 for r in rows if r.review in AUDITED)})
    return lots


def audit_queue(output_root: Path, lot: str) -> tuple[list[ReviewItem], list[str]]:
    """Aprovadas do lote: as automáticas das menos para as mais confiáveis; depois as
    aprovadas numa verificação manual, na ordem da planilha (Q-b′); por último, as já
    auditadas, na mesma ordem."""
    lot_dir = Path(output_root) / lot
    batch_date = _lot_date(lot)
    warnings: list[str] = []
    rows = _approved_rows(lot_dir)
    if rows is None:
        return [], [f"Lote {lot}: a planilha de controle não pôde ser lida."]
    try:
        annotated = _annotated_index(lot_dir)
        records = load_detections(folders.system_dir(lot_dir) / detections_file_name(batch_date))
    except (ExtractionFileError, DetectionsFileError):
        annotated, records = {}, {}
        warnings.append(f"Lote {lot}: os arquivos do sistema não puderam ser lidos; as fotos "
                        "aparecem sem os valores anotados, sem as molduras e sem a confiança.")
    present = _approved_present(lot_dir)
    missing = sum(1 for r in rows if r.photo_name not in present)
    if missing:
        warnings.append(f"Lote {lot}: {missing} foto(s) aprovada(s) na planilha não estão na "
                        "pasta Aprovadas e ficaram fora da fila.")
    manual = history.manually_approved(history.history_path(lot_dir, batch_date))
    rows = [r for r in rows if r.photo_name in present]
    is_manual = {r.photo_name: r.review is Review.VERIFIED or r.photo_name in manual
                 for r in rows}

    def confidence(row: ControlRow) -> float:
        conf = photo_confidence(records.get(row.photo_name), row.meter_type)
        return -1.0 if conf is None else conf  # sem confiança: a mais crítica

    def block(group: list[ControlRow]) -> list[ControlRow]:
        automatic = sorted((r for r in group if not is_manual[r.photo_name]), key=confidence)
        return automatic + [r for r in group if is_manual[r.photo_name]]  # ordem da planilha

    # As já auditadas vão para o fim, com a mesma ordem interna (pedido do autor, T8.6)
    ordered = block([r for r in rows if r.review not in AUDITED]) \
        + block([r for r in rows if r.review in AUDITED])
    items = [ReviewItem(lot, lot_dir / "Aprovadas" / r.photo_name, r,
                        annotated.get(r.photo_name), records.get(r.photo_name), audit=True,
                        manual=is_manual[r.photo_name])
             for r in ordered]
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
    confidence = photo_confidence(record, row.meter_type)
    if item.audit:  # na auditoria, os campos partem dos valores aprovados na planilha
        consumption_value = "" if row.reading is None else str(row.reading)
        serial_value, consumption_ok, serial_ok = row.meter_number or "", True, True
    else:
        consumption_value = (consumption.text or "") if consumption else ""
        serial_value = (serial.text or "") if serial else ""
        consumption_ok, serial_ok = bool(consumption and consumption.ok), bool(serial and serial.ok)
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
        "consumption": consumption_value,
        "consumption_ok": consumption_ok,
        "consumption_annotated": "" if item.annotated is None else str(item.annotated.reading),
        "serial": serial_value,
        "serial_ok": serial_ok,
        "serial_annotated": ("" if item.annotated is None
                             else item.annotated.expected_meter_number),
        "altered": is_altered(item),
        "audit": item.audit,
        "confidence": None if confidence is None else round(100 * confidence),
        "verified": item.manual or row.review is Review.VERIFIED,
        "audited": row.review.value if row.review in AUDITED else "",
    }


# ---------------------------------------------------------------------
# Rascunho da revisão (T-b′) e gravação definitiva (T8.5b)
# ---------------------------------------------------------------------

DRAFT_FORMAT = 1
_CONSUMPTION_CODES = {"03", "003"}


class ReviewLockedError(Exception):
    """A planilha ou o histórico de um lote está aberto em outro programa."""

    def __init__(self, file_name: str) -> None:
        super().__init__(file_name)
        self.file_name = file_name


@dataclass(frozen=True)
class Entry:
    """O que o analista fez numa foto da fila, guardado no rascunho."""

    consumption: str        # só dígitos, como digitado
    serial: str             # letras e dígitos, em maiúsculas
    not_consumption: bool   # botão "Função da imagem não é consumo" (D8′)
    confirmed: bool         # passou por "Validar"
    illegible_consumption: bool = False  # botão "Indefinido" do consumo (I-b, T8.8)
    illegible_serial: bool = False       # botão "Indefinido" do número (I-b, T8.8)

    @property
    def illegible(self) -> bool:
        return self.illegible_consumption or self.illegible_serial

    def problems(self) -> list[str]:
        """O que impede a confirmação (a janela bloqueia o "Próxima")."""
        found = []
        if not (self.not_consumption or self.illegible_consumption) \
                and not self.consumption.isdigit():
            found.append("Preencha o consumo só com números.")
        if not self.illegible_serial and not (self.serial.isalnum() and self.serial.isascii()):
            found.append("Preencha o número do medidor só com letras e números.")
        return found


def _lot_date(lot: str):
    return datetime.strptime(lot, _DATE_FORMAT).date()


def draft_path(lot_dir: Path, audit: bool = False) -> Path:
    kind = "auditoria" if audit else "revisao"
    return folders.system_dir(lot_dir) / f"Rascunho_{kind}_{lot_dir.name}.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="~tmp_", suffix=".json")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_draft(path: Path) -> dict[str, dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["fotos"] if data.get("formato") == DRAFT_FORMAT else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def save_entry(item: ReviewItem, entry: Entry) -> None:
    """Grava a foto no rascunho do lote (a cada "Próxima" e a cada navegação)."""
    path = draft_path(item.path.parent.parent, item.audit)
    photos = _read_draft(path)
    photos[item.path.name] = {"consumo": entry.consumption, "numero": entry.serial,
                              "nao_consumo": entry.not_consumption,
                              "conferida": entry.confirmed,
                              "consumo_indefinido": entry.illegible_consumption,
                              "numero_indefinido": entry.illegible_serial}
    _write_json(path, {"formato": DRAFT_FORMAT, "fotos": photos})


def load_entries(items: list[ReviewItem]) -> dict[int, Entry]:
    """Rascunhos dos lotes da fila, pela posição na fila."""
    cache: dict[Path, dict] = {}
    entries = {}
    for i, item in enumerate(items):
        path = draft_path(item.path.parent.parent, item.audit)
        photos = cache.setdefault(path, _read_draft(path) if path.exists() else {})
        data = photos.get(item.path.name)
        if data:
            entries[i] = Entry(str(data["consumo"]), str(data["numero"]),
                               bool(data["nao_consumo"]), bool(data["conferida"]),
                               bool(data.get("consumo_indefinido", False)),
                               bool(data.get("numero_indefinido", False)))
    return entries


def discard_drafts(items: list[ReviewItem]) -> None:
    for lot_dir, audit in {(item.path.parent.parent, item.audit) for item in items}:
        draft_path(lot_dir, audit).unlink(missing_ok=True)


def is_altered(item: ReviewItem) -> bool | None:
    """True se a foto mudou depois do processamento (H-b); None se não há impressão."""
    if item.record is None or item.record.sha256 is None:
        return None
    return fingerprint(item.path) != item.record.sha256


def _function_for(item: ReviewItem) -> str | None:
    """Coluna Funcao de uma foto confirmada como consumo pelo analista."""
    if item.row.meter_type is not MeterType.DIGITAL:
        return None
    code = item.record.function_class if item.record else None
    return None if code == "vazio" else FUNCTION_OK


def _not_consumption_function(item: ReviewItem) -> str | None:
    code = item.record.function_class if item.record else None
    if code and code.isdigit() and code not in _CONSUMPTION_CODES:
        return wrong_function(code)
    return None


def apply_entry(item: ReviewItem, entry: Entry) -> ControlRow:
    """Linha da planilha depois da conferência do analista (spec 12.3; D8′; R-a)."""
    row = item.row
    if entry.not_consumption:
        return _not_consumption_row(item, entry, Review.NOT_CONSUMPTION)
    if entry.illegible:
        return _illegible_row(item, entry, Review.ILLEGIBLE)
    return replace(row, meter_number=entry.serial, function=_function_for(item),
                   reading=int(entry.consumption), status=Status.APPROVED, reason=None,
                   review=Review.VERIFIED)


def _illegible_row(item: ReviewItem, entry: Entry, review: Review) -> ControlRow:
    """I-b (T8.8): campo ilegível para uma pessoa. A foto vai para Baixa qualidade; o
    campo indefinido fica NAN e o legível é mantido."""
    reading = None if entry.illegible_consumption else int(entry.consumption)
    return replace(item.row, meter_number=None if entry.illegible_serial else entry.serial,
                   function=None if reading is None else _function_for(item), reading=reading,
                   status=Status.REJECTED_LOW_QUALITY, reason=Reason.ILLEGIBLE_MANUAL,
                   review=review)


def _not_consumption_row(item: ReviewItem, entry: Entry, review: Review) -> ControlRow:
    """F-b: o visor mostra outra função; a foto sai das aprovações e das pendências."""
    return replace(item.row, meter_number=entry.serial or None,
                   function=_not_consumption_function(item), reading=None,
                   status=Status.REJECTED_NOT_CONSUMPTION,
                   reason=Reason.WRONG_FUNCTION_DISPLAY, review=review)


def apply_audit(item: ReviewItem, entry: Entry) -> ControlRow:
    """Linha da planilha depois da auditoria (T8.6). Sem mudança: "Auditada - confirmada";
    com o consumo ou o número mudado: "Auditada - corrigida". "Função não é consumo"
    leva a foto para Rejeitadas\\Função incorreta (F-b)."""
    row = item.row
    if entry.not_consumption:
        return _not_consumption_row(item, entry, Review.AUDIT_NOT_CONSUMPTION)
    if entry.illegible:
        return _illegible_row(item, entry, Review.AUDIT_ILLEGIBLE)
    reading, serial = int(entry.consumption), entry.serial
    corrected = reading != row.reading or serial != (row.meter_number or "")
    return replace(row, meter_number=serial, reading=reading,
                   review=Review.AUDIT_CORRECTED if corrected else Review.AUDIT_CONFIRMED)


def _ensure_writable(path: Path) -> None:
    """Falha antes de gravar qualquer coisa se o arquivo estiver aberto em outro programa
    (o Excel trava a planilha e também o CSV do histórico)."""
    if not path.exists():
        return
    try:
        with path.open("r+b"):
            pass
    except PermissionError as exc:
        raise ReviewLockedError(path.name) from exc


def _eligible(item: ReviewItem, before: ControlRow) -> bool:
    """A linha ainda está no estado que pôs a foto na fila (ninguém a mudou por fora)."""
    if item.audit:
        return before.status is Status.APPROVED  # reauditar é permitido (Q-b′)
    return before.status is Status.NEEDS_REVIEW


def _target(item: ReviewItem, row: ControlRow) -> Path:
    return item.path.parent.parent.joinpath(*row.destination)


def _recovered(item: ReviewItem, before: ControlRow) -> bool:
    """A planilha já tem a conferência, mas a foto não foi movida (gravação interrompida)."""
    return (not _eligible(item, before) and before.review is not None
            and before.destination is not None and _target(item, before) != item.path.parent)


def commit(items: list[ReviewItem], entries: dict[int, Entry],
           now: datetime | None = None, user: str | None = None) -> dict:
    """Grava as fotos validadas, lote a lote: planilha -> histórico -> movimentação (E71).

    Vale para a verificação e para a auditoria (pelo `audit` de cada foto). Antes de
    gravar, confere se a planilha e o histórico do lote estão livres; se algum estiver
    aberto, levanta ReviewLockedError e nada daquele lote muda. Os lotes já gravados
    ficam gravados, e o rascunho deles é apagado. Uma foto cuja conferência já está na
    planilha, mas que não foi movida (gravação interrompida), é movida agora.
    """
    by_lot: dict[Path, list[tuple[ReviewItem, Entry]]] = {}
    for i, entry in entries.items():
        if entry.confirmed and not entry.problems():
            by_lot.setdefault(items[i].path.parent.parent, []).append((items[i], entry))
    totals = {"approved": 0, "rejected": 0, "not_consumption": 0, "illegible": 0,
              "confirmed": 0, "corrected": 0, "missing": 0}
    for lot_dir, done in by_lot.items():
        batch_date = _lot_date(lot_dir.name)
        control = lot_dir / control_file_name(batch_date)
        log = history.history_path(lot_dir, batch_date)
        _ensure_writable(control)
        _ensure_writable(log)
        rows, executions = read_control(control)  # lê de novo: a planilha pode ter mudado
        current = {r.photo_name: r for r in rows}
        changes: dict[str, tuple[ReviewItem, ControlRow, ControlRow]] = {}
        moves: list[tuple[ReviewItem, ControlRow]] = []
        for item, entry in done:
            before = current.get(item.path.name)
            if before is None:
                continue
            if _recovered(item, before):
                moves.append((item, before))  # gravada antes, falta só mover
                continue
            if not _eligible(item, before):
                continue
            rule = apply_audit if item.audit else apply_entry
            after = rule(replace(item, row=before), entry)
            changes[item.path.name] = (item, before, after)
            moves.append((item, after))
        if changes:
            new_rows = [changes[r.photo_name][2] if r.photo_name in changes else r
                        for r in rows]
            try:
                write_control(control, new_rows, executions)
            except ControlFileError as exc:
                raise ReviewLockedError(control.name) from exc
            try:
                history.append(log, [history.change_line(
                    history.AUDIT if item.audit else history.VERIFICATION, before, after,
                    "arquivo alterado após o processamento" if is_altered(item) else "")
                    for item, before, after in changes.values()], now, user)
            except history.HistoryLockedError as exc:
                raise ReviewLockedError(log.name) from exc
        for item, row in moves:
            folder = _target(item, row)
            if folder == item.path.parent:
                continue  # auditada e mantida em Aprovadas
            if item.path.exists():
                folder.mkdir(parents=True, exist_ok=True)
                os.replace(item.path, folder / item.path.name)
                totals["approved" if row.status is Status.APPROVED else "rejected"] += 1
            else:
                totals["missing"] += 1
        for _, _, after in changes.values():
            totals["not_consumption"] += after.status is Status.REJECTED_NOT_CONSUMPTION
            totals["illegible"] += after.reason is Reason.ILLEGIBLE_MANUAL
            totals["confirmed"] += after.review is Review.AUDIT_CONFIRMED
            totals["corrected"] += after.review is Review.AUDIT_CORRECTED
        for audit in {item.audit for item, _ in done}:
            draft_path(lot_dir, audit).unlink(missing_ok=True)
    return totals
