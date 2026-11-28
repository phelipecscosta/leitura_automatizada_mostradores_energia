"""Registro das detecções do lote, para o painel de revisão (G-a′; ET8, T8.2).

Uma entrada por foto que passou pela segunda porta do detector: o tipo, as caixas
escolhidas do consumo e do número de série, as leituras livres do comitê e o selo de
cada campo (ok: Aprovado; não ok: Revisar). A planilha guarda só o primeiro motivo
(spec 2.5, item 1.7); o painel precisa saber, campo a campo, o que reprovou.

O arquivo Deteccoes_DDMMAAAA.json fica em "Arquivos do sistema", na pasta do lote.
No processamento complementar, as entradas das fotos reprocessadas são substituídas
(ou removidas, se a foto não passou mais da porta) e as demais ficam intactas, como na
planilha (spec 2.5, item 2.2). A gravação é atômica.

[Dados sensíveis] O arquivo tem nomes de fotos e valores lidos do cliente: fica só na
pasta de saída, que o código recusa dentro de um repositório.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
import hashlib
from datetime import date
from pathlib import Path

FORMAT = 1


class DetectionsFileError(ValueError):
    """Arquivo de detecções inválido. A mensagem é exibível e não mostra valores."""


@dataclass(frozen=True)
class FieldRecord:
    """Um campo da foto: caixa escolhida, classe do recorte, leitura livre e selo."""

    box: tuple[float, float, float, float] | None  # (x0, y0, x1, y1) em pixels da foto
    field_class: str | None  # classe do detector usada no recorte (margem da classe)
    text: str | None         # leitura livre do comitê; None se o leitor não rodou
    log_conf: float | None
    ok: bool                 # True: Aprovado; False: Revisar
    confidence: float | None = None  # calibrada pela temperatura (spec 11); a informada


@dataclass(frozen=True)
class PhotoRecord:
    """Detecções e leituras de uma foto."""

    photo: str
    meter_type: str | None   # texto da coluna Tipo do medidor; None: N.A.
    consumption: FieldRecord
    serial: FieldRecord
    function_class: str | None = None          # classe mais provável da cabeça (digital)
    function_p_consumption: float | None = None  # P(vazio) + P(03) + P(003)
    function_ok: bool | None = None            # None: não se aplica (ciclométrico)
    sha256: str | None = None  # impressão digital da foto no processamento (H-b, T8.5b)


def empty_field(box=None, field_class: str | None = None) -> FieldRecord:
    """Campo sem leitura (o leitor não rodou ou não havia caixa): sempre a revisar."""
    return FieldRecord(as_box(box), field_class, None, None, False)


def as_box(box) -> tuple[float, float, float, float] | None:
    """Caixa do detector (array) -> tupla de floats arredondados a 0,1 px."""
    if box is None:
        return None
    return tuple(round(float(v), 1) for v in box)


def fingerprint(path: Path | str) -> str:
    """SHA-256 do arquivo da foto (H-b): mostra se ela mudou depois do processamento."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def detections_file_name(batch_date: date) -> str:
    return f"Deteccoes_{batch_date:%d%m%Y}.json"


def _field_from(data: dict) -> FieldRecord:
    box = data["box"]
    return FieldRecord(None if box is None else tuple(float(v) for v in box),
                       data["field_class"], data["text"], data["log_conf"], bool(data["ok"]),
                       data.get("confidence"))  # ausente nos lotes anteriores à T8.6


def _record_from(data: dict) -> PhotoRecord:
    return PhotoRecord(data["photo"], data["meter_type"], _field_from(data["consumption"]),
                       _field_from(data["serial"]), data["function_class"],
                       data["function_p_consumption"], data["function_ok"],
                       data.get("sha256"))  # ausente nos lotes anteriores à T8.5b


def load_detections(path: Path | str) -> dict[str, PhotoRecord]:
    """Entradas por nome da foto; arquivo inexistente devolve um dicionário vazio."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("formato") != FORMAT:
            raise ValueError
        return {name: _record_from(entry) for name, entry in data["fotos"].items()}
    except (ValueError, KeyError, TypeError) as exc:
        raise DetectionsFileError("O arquivo de detecções do lote está inválido.") from exc


def save_detections(path: Path | str, records: Iterable[PhotoRecord],
                    processed: Iterable[str]) -> dict[str, PhotoRecord]:
    """Mescla e grava: as fotos de `processed` perdem a entrada antiga e recebem a nova,
    se houver. Devolve o conteúdo gravado."""
    path = Path(path)
    merged = load_detections(path)
    for name in processed:
        merged.pop(name, None)
    for record in records:
        merged[record.photo] = record
    payload = {"formato": FORMAT,
               "fotos": {name: asdict(merged[name]) for name in sorted(merged)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="~tmp_", suffix=".json")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return merged
