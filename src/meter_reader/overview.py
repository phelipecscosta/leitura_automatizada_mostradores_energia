"""Situação acumulada da pasta "Imagens processadas" (ET9, T9.10; decisão O-a).

Ao abrir o programa, a janela mostra a soma dos status atuais de todos os lotes, lida
das planilhas de controle: as fotos já verificadas no painel contam pelo status novo, e
"Necessita de verificação" é o que está pendente de fato. O resultado de um
processamento continua sendo mostrado como antes (spec 2.4, ação 6).

Só lê as planilhas; nunca grava nada. Uma planilha que não pode ser lida (aberta de
forma exclusiva, corrompida ou ausente) vira um aviso, sem impedir as demais.
"""

from __future__ import annotations

import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from meter_reader.contracts import Status
from meter_reader.control_sheet import ControlFileError, control_file_name, read_control

_DATE_FORMAT = "%d%m%Y"  # nome da pasta do lote (spec 2.3)

# Status que contam como rejeitados na tabela por lote (inclui a decisão do painel, F-b)
REJECTED = frozenset({Status.REJECTED_OTHER, Status.REJECTED_LOW_QUALITY,
                      Status.REJECTED_MULTIPLE, Status.REJECTED_CORRUPTED,
                      Status.REJECTED_NOT_LISTED, Status.REJECTED_NOT_CONSUMPTION})


@dataclass
class LotCounts:
    """Contagem dos status de um lote, pela planilha de controle."""

    date: datetime
    by_status: Counter = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return sum(self.by_status.values())

    @property
    def rejected(self) -> int:
        return sum(self.by_status[s] for s in REJECTED)


@dataclass
class Overview:
    """Soma de todos os lotes, as contagens por lote e os avisos."""

    lots: list[LotCounts]
    warnings: list[str]

    @property
    def by_status(self) -> Counter:
        total = Counter()
        for lot in self.lots:
            total.update(lot.by_status)
        return total

    @property
    def total(self) -> int:
        return sum(lot.total for lot in self.lots)


def overview(output_root: Path | str) -> Overview:
    """Lê a planilha de cada pasta de lote (DDMMAAAA), em ordem de data."""
    root = Path(output_root)
    found = []
    for path in root.iterdir() if root.is_dir() else []:
        try:
            found.append((datetime.strptime(path.name, _DATE_FORMAT), path))
        except ValueError:
            continue  # pastas que não são de lote são ignoradas
    lots, warnings = [], []
    for batch_date, lot_dir in sorted(found):
        label = f"{batch_date:%d/%m/%Y}"
        sheet = lot_dir / control_file_name(batch_date)
        if not sheet.is_file():
            warnings.append(f"Lote {label}: planilha de controle não encontrada.")
            continue
        try:
            rows, _ = read_control(sheet)
        except (ControlFileError, OSError, zipfile.BadZipFile, KeyError, ValueError):
            warnings.append(f"Lote {label}: a planilha de controle não pôde ser lida.")
            continue
        lots.append(LotCounts(batch_date, Counter(row.status for row in rows)))
    return Overview(lots, warnings)
