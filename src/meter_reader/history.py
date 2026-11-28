"""Histórico do lote, só de acréscimos (H-a e H-b; ET8, T8.5b).

Historico_DDMMAAAA.csv, em "Arquivos do sistema": uma linha por processamento e uma por
foto verificada ou auditada, com data e hora, usuário do Windows, ação e os valores antes
e depois. Ninguém o reescreve: o software só acrescenta linhas. Separador ";" e UTF-8 com
BOM, para abrir certo no Excel.

[Dados sensíveis] Tem nomes de fotos e valores do cliente: fica só na pasta de saída.
"""

from __future__ import annotations

import csv
import getpass
from datetime import date, datetime
from pathlib import Path

from meter_reader import folders
from meter_reader.contracts import ControlRow

COLUMNS = ("Data e hora", "Usuário", "Ação", "Foto", "Status antes", "Status depois",
           "Número antes", "Número depois", "Leitura antes", "Leitura depois",
           "Função antes", "Função depois", "Observação")
PROCESSING, VERIFICATION, AUDIT = "Processamento", "Verificação", "Auditoria"


class HistoryLockedError(OSError):
    """O histórico está aberto em outro programa e não aceitou a linha."""


def history_file_name(batch_date: date) -> str:
    return f"Historico_{batch_date:%d%m%Y}.csv"


def history_path(lot: Path | str, batch_date: date) -> Path:
    return folders.system_dir(lot) / history_file_name(batch_date)


def current_user() -> str:
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return "desconhecido"


def _text(value) -> str:
    return "NAN" if value is None else str(value)


def change_line(action: str, before: ControlRow, after: ControlRow, note: str = "") -> list:
    """Linha de uma foto verificada ou auditada."""
    return [action, before.photo_name, before.status, after.status,
            _text(before.meter_number), _text(after.meter_number),
            _text(before.reading), _text(after.reading),
            _text(before.function), _text(after.function), note]


def event_line(action: str, note: str) -> list:
    """Linha de um evento do lote (um processamento, por exemplo)."""
    return [action, "", "", "", "", "", "", "", "", "", note]


def append(path: Path, lines: list[list], now: datetime | None = None,
           user: str | None = None) -> None:
    """Acrescenta as linhas, criando o arquivo com o cabeçalho se ele não existir."""
    if not lines:
        return
    stamp = (now or datetime.now()).isoformat(sep=" ", timespec="seconds")
    who = user or current_user()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    try:
        with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            if new:
                writer.writerow(COLUMNS)
            writer.writerows([stamp, who, *line] for line in lines)
    except PermissionError as exc:
        raise HistoryLockedError(path.name) from exc


def manually_approved(path: Path) -> set[str]:
    """Fotos aprovadas numa verificação manual, pelas linhas "Verificação" do histórico.

    A coluna Revisão guarda só a última conferência; depois de uma auditoria, é o
    histórico que lembra que a foto passou por uma pessoa (Q-b′, T8.6).
    """
    if not Path(path).exists():
        return set()
    from meter_reader.contracts import Status
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle, delimiter=";"))
    except (OSError, UnicodeDecodeError):
        return set()
    action, photo, after = COLUMNS.index("Ação"), COLUMNS.index("Foto"), \
        COLUMNS.index("Status depois")
    return {r[photo] for r in rows[1:] if len(r) > after and r[action] == VERIFICATION
            and r[after] == Status.APPROVED}
