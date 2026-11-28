"""Planilha de Parâmetros (spec 2.6; itens 9 e 13.4 da 2.5; ET8, T8.3).

Os Parâmetros são a última barreira antes da aprovação: a faixa de leitura plausível
de cada medidor e a criticidade do cliente. Eles só retiram imagens da aprovação
(para "Não processada" ou "Verificar") e nunca aprovam uma imagem (spec 2.6.6).

Leitura estrita, com correções que não mudam o sentido do valor: espaços nas pontas,
letras minúsculas, leitura digitada como texto e 12,0 lido como 12. O número do medidor
precisa estar como texto (Z-b): uma célula numérica perdeu os zeros à esquerda ao
passar pelo Excel, e o software não tem como recuperá-los. As mensagens indicam a linha
e a coluna, nunca o valor (mesma política do BaseExtracao, E16), e remetem à aba
Instruções do modelo.
"""

from __future__ import annotations

import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from meter_reader.contracts import ControlRow, Reason, Rejection, Status

SHEET = "Parâmetros"
INSTRUCTIONS_SHEET = "Instruções"
TEMPLATE_NAME = "Modelo_Parametros.xlsx"
METER, CRITICALITY, LAST, MAXIMUM = ("Número do medidor", "Criticidade", "Última leitura",
                                     "Leitura máxima esperada")
COLUMNS = (METER, CRITICALITY, LAST, MAXIMUM)
CRITICALITIES = ("A", "B")
MAX_LISTED_PROBLEMS = 20

REJECTION_NOT_IN_PARAMETERS = Rejection(Status.NOT_PROCESSED, Reason.NOT_IN_PARAMETERS)

_METER_RE = re.compile(r"^[A-Z0-9]+$")
_INTEGER_TEXT_RE = re.compile(r"^\d+$")
_SEE_INSTRUCTIONS = "Veja a aba Instruções do modelo."


class ParametersFileError(ValueError):
    """Planilha de Parâmetros que não pode ser aberta. A mensagem é exibível."""


@dataclass(frozen=True)
class MeterParameters:
    """Uma linha válida da planilha."""

    criticality: str  # "A" ou "B"
    last_reading: int
    max_reading: int


@dataclass(frozen=True)
class ParametersTable:
    """Planilha válida: os parâmetros por número do medidor e o nome do arquivo."""

    file_name: str
    by_meter: dict[str, MeterParameters]

    @property
    def state(self) -> str:
        """Texto da aba Execução e do feedback (spec 2.5, item 1.8)."""
        return f"ativa ({self.file_name})"

    def get(self, meter_number: str) -> MeterParameters | None:
        return self.by_meter.get(meter_number)


@dataclass(frozen=True)
class ValidationResult:
    """Resultado da validação: a tabela (se válida) e os problemas, prontos para exibir."""

    table: ParametersTable | None
    problems: list[str]

    @property
    def valid(self) -> bool:
        return self.table is not None


# ---------------------------------------------------------------------
# Regras do pipeline: filtro (item 9) e validador 13.4
# ---------------------------------------------------------------------


def filter_row(name: str, expected_meter: str, table: ParametersTable | None,
               meter_type=None) -> ControlRow | None:
    """Item 9: medidor fora da planilha vira "Não processada" e fica na origem.
    None: a imagem segue (ou não há planilha)."""
    if table is None or table.get(expected_meter) is not None:
        return None
    return ControlRow.rejected(name, REJECTION_NOT_IN_PARAMETERS, meter_type)


def validate_row(row: ControlRow, expected_meter: str,
                 table: ParametersTable | None) -> ControlRow:
    """Item 13.4: só age numa linha que seria aprovada. Criticidade A vem antes da faixa,
    pela ordem dos motivos (spec 2.5, item 1.7). Os campos lidos são mantidos."""
    if table is None or row.status is not Status.APPROVED:
        return row
    entry = table.get(expected_meter)
    if entry is None:  # o filtro já tirou estas fotos; aqui só por segurança
        return replace(row, status=Status.NOT_PROCESSED, reason=Reason.NOT_IN_PARAMETERS,
                       meter_number=None, function=None, reading=None)
    if entry.criticality == "A":
        reason = Reason.HIGH_CRITICALITY
    elif not entry.last_reading <= row.reading <= entry.max_reading:
        reason = Reason.OUT_OF_PARAMETERS
    else:
        return row
    return replace(row, status=Status.NEEDS_REVIEW, reason=reason)


# ---------------------------------------------------------------------
# Leitura e validação (spec 2.6.3)
# ---------------------------------------------------------------------


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _meter(value, line: int, problems: list[str]) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        problems.append(f"Linha {line}, {METER}: a célula está como número, e o Excel pode "
                        f"ter apagado zeros à esquerda. {_SEE_INSTRUCTIONS}")
        return None
    text = _text(value).upper()
    if not _METER_RE.fullmatch(text):
        problems.append(f"Linha {line}, {METER}: use só letras e números, sem espaços "
                        "nem símbolos.")
        return None
    return text


def _reading(value, column: str, line: int, problems: list[str]) -> int | None:
    if isinstance(value, bool):
        value = None
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)  # 12,0 digitado no Excel
    elif isinstance(value, str) and _INTEGER_TEXT_RE.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        problems.append(f"Linha {line}, {column}: use um número inteiro, sem pontos, "
                        "vírgulas nem casas decimais.")
        return None
    if number < 0:
        problems.append(f"Linha {line}, {column}: a leitura não pode ser negativa.")
        return None
    return number


def _header_positions(header: tuple) -> tuple[dict[str, int], list[str]]:
    names = [_text(v) for v in header]
    positions = {c: names.index(c) for c in COLUMNS if c in names}
    missing = [c for c in COLUMNS if c not in positions]
    return positions, [f"Coluna ausente: {c}. {_SEE_INSTRUCTIONS}" for c in missing]


def _summarize(problems: list[str]) -> list[str]:
    if len(problems) <= MAX_LISTED_PROBLEMS:
        return problems
    extra = len(problems) - MAX_LISTED_PROBLEMS
    return problems[:MAX_LISTED_PROBLEMS] + [f"E mais {extra} problema(s) do mesmo tipo."]


def validate_parameters(path: Path | str) -> ValidationResult:
    """Lê e valida a planilha inteira. Nunca levanta exceção por conteúdo: devolve os
    problemas para a interface exibir (spec 2.4, ação 3.4.2)."""
    path = Path(path)
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return ValidationResult(None, ["Não foi possível abrir a planilha. Confira se o "
                                       "arquivo é um .xlsx e se não está aberto no Excel."])
    try:
        sheet = workbook[SHEET] if SHEET in workbook.sheetnames else workbook.worksheets[0]
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            return ValidationResult(None, ["A planilha está vazia. " + _SEE_INSTRUCTIONS])
        positions, problems = _header_positions(header)
        if problems:
            return ValidationResult(None, problems)
        by_meter: dict[str, MeterParameters] = {}
        first_line: dict[str, int] = {}
        for line, values in enumerate(rows, start=2):
            cells = {c: values[i] if i < len(values) else None for c, i in positions.items()}
            if all(_text(v) == "" for v in cells.values()):
                continue  # linha vazia deixada pelo Excel
            blanks = [c for c in COLUMNS if _text(cells[c]) == ""]
            for c in blanks:
                problems.append(f"Linha {line}, {c}: célula em branco.")
            if blanks:
                continue
            meter = _meter(cells[METER], line, problems)
            criticality = _text(cells[CRITICALITY]).upper()
            if criticality not in CRITICALITIES:
                problems.append(f"Linha {line}, {CRITICALITY}: use A ou B.")
            last = _reading(cells[LAST], LAST, line, problems)
            maximum = _reading(cells[MAXIMUM], MAXIMUM, line, problems)
            if last is not None and maximum is not None and maximum < last:
                problems.append(f"Linha {line}: a {MAXIMUM} é menor que a {LAST}.")
                continue
            if meter is None or criticality not in CRITICALITIES or None in (last, maximum):
                continue
            if meter in first_line:
                problems.append(f"Linha {line}, {METER}: número repetido (já aparece na "
                                f"linha {first_line[meter]}).")
                continue
            first_line[meter] = line
            by_meter[meter] = MeterParameters(criticality, last, maximum)
    finally:
        workbook.close()
    if not problems and not by_meter:
        problems.append("A planilha não tem nenhuma linha de medidor.")
    if problems:
        return ValidationResult(None, _summarize(problems))
    return ValidationResult(ParametersTable(path.name, by_meter), [])


def load_parameters(path: Path | str) -> ParametersTable:
    """Para o comando de linha: a tabela, ou erro com os problemas encontrados."""
    result = validate_parameters(path)
    if not result.valid:
        raise ParametersFileError("Planilha de Parâmetros inválida:\n  "
                                  + "\n  ".join(result.problems))
    return result.table


# ---------------------------------------------------------------------
# Modelo para download (spec 2.4, ação 3.4.1)
# ---------------------------------------------------------------------

INSTRUCTIONS = (
    ("Para que serve", None),
    ("A planilha de Parâmetros é opcional. Ela é a última conferência antes de uma leitura "
     "ser aprovada: indica a faixa de leitura esperada de cada medidor e a criticidade do "
     "cliente. Ela nunca aprova uma leitura; só manda para conferência humana o que estiver "
     "fora do esperado.", "texto"),
    ("Colunas (todas obrigatórias, sem células em branco)", None),
    ("Número do medidor: o mesmo número do BaseExtracao, só letras e números. A coluna já "
     "vem formatada como Texto, para não perder zeros à esquerda.", "texto"),
    ("Criticidade: A (grandes consumidores, em que um erro custa muito) ou B. Toda leitura "
     "de um medidor A vai para conferência humana.", "texto"),
    ("Última leitura: número inteiro, sem pontos nem vírgulas.", "texto"),
    ("Leitura máxima esperada: número inteiro, maior ou igual à Última leitura.", "texto"),
    ("O que acontece com cada foto", None),
    ("Medidor que não está na planilha: a foto não é processada e fica na pasta de origem, "
     "com o status \"Não processada\".", "texto"),
    ("Leitura menor que a Última leitura ou maior que a Leitura máxima esperada: a foto vai "
     "para conferência, com o motivo \"Leitura fora dos Parâmetros\".", "texto"),
    ("Como copiar números de um arquivo .csv sem perder os zeros à esquerda", None),
    ("Não abra o .csv com dois cliques: o Excel apaga os zeros à esquerda (00123 vira 123) "
     "e o software recusa essas células. Faça assim:", "texto"),
    ("1. Com esta planilha aberta, crie uma pasta de trabalho nova em branco (Ctrl+N).", "passo"),
    ("2. Na planilha nova, vá em Dados > De Texto/CSV e escolha o arquivo .csv.", "passo"),
    ("3. Na janela que abrir, clique em Transformar Dados.", "passo"),
    ("4. Clique no símbolo 123 ou ABC123 no título da coluna do número do medidor e escolha "
     "Texto. Se aparecer um aviso, clique em Substituir atual.", "passo"),
    ("5. Clique em Fechar e Carregar. Os números aparecem com os zeros.", "passo"),
    ("6. Selecione os números, copie (Ctrl+C) e, nesta planilha, clique na primeira célula "
     "vazia da coluna Número do medidor.", "passo"),
    ("7. Cole só os valores: Ctrl+Alt+V, escolha Valores e clique em OK. Colar com Ctrl+V "
     "traz o formato do outro arquivo e pode desfazer o Texto.", "passo"),
    ("Se o software apontar \"a célula está como número\", repita os passos acima para as "
     "linhas indicadas. Digitar os números à mão nesta coluna também funciona.", "texto"),
)


def write_template(path: Path | str) -> Path:
    """Grava o modelo vazio, com a aba Instruções, de forma atômica."""
    path = Path(path)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = SHEET
    sheet.append(COLUMNS)
    green = PatternFill("solid", fgColor="E6F6EC")  # verde claro do design system
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="00402A")
        cell.fill = green
    for col, width in zip("ABCD", (24, 14, 18, 26)):
        sheet.column_dimensions[col].width = width
    for row in range(2, 5002):  # coluna do número como Texto (Z-b)
        sheet.cell(row, 1).number_format = "@"
    criticality = DataValidation(type="list", formula1='"A,B"', allow_blank=True,
                                 showErrorMessage=True, errorTitle="Criticidade",
                                 error="Use A ou B.")
    sheet.add_data_validation(criticality)
    criticality.add("B2:B5001")
    readings = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0",
                              allow_blank=True, showErrorMessage=True,
                              errorTitle="Leitura", error="Use um número inteiro.")
    sheet.add_data_validation(readings)
    readings.add("C2:D5001")
    sheet.freeze_panes = "A2"

    guide = workbook.create_sheet(INSTRUCTIONS_SHEET)
    guide.column_dimensions["A"].width = 110
    for text, kind in INSTRUCTIONS:
        guide.append([text])
        cell = guide.cell(guide.max_row, 1)
        cell.alignment = Alignment(wrap_text=True, vertical="top",
                                   indent=2 if kind == "passo" else 0)
        if kind is None:
            cell.font = Font(bold=True, size=13, color="00402A")

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="~tmp_", suffix=".xlsx")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        workbook.save(tmp)
        os.replace(tmp, path)
    except PermissionError as exc:
        raise ParametersFileError("O arquivo do modelo está aberto em outro programa. "
                                  "Feche-o e tente novamente.") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return path
