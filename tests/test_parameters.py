"""Testes da planilha de Parâmetros (spec 2.6; T8.3), com planilhas sintéticas."""

from __future__ import annotations

import pytest
from openpyxl import Workbook, load_workbook

from meter_reader import parameters as pm
from meter_reader.contracts import ControlRow, MeterType, Reason, Status

HEADER = list(pm.COLUMNS)


def _sheet(tmp_path, rows, header=HEADER, name="Parametros.xlsx"):
    wb = Workbook()
    ws = wb.active
    ws.title = pm.SHEET
    ws.append(header)
    for r in rows:
        ws.append(list(r))
    path = tmp_path / name
    wb.save(path)
    return path


def test_template_has_header_text_column_and_instructions(tmp_path) -> None:
    path = pm.write_template(tmp_path / pm.TEMPLATE_NAME)
    wb = load_workbook(path)
    assert wb.sheetnames == [pm.SHEET, pm.INSTRUCTIONS_SHEET]
    ws = wb[pm.SHEET]
    assert tuple(c.value for c in ws[1]) == pm.COLUMNS
    assert ws["A2"].number_format == "@"  # número do medidor como Texto (Z-b)
    guide = " ".join(str(c.value) for c in wb[pm.INSTRUCTIONS_SHEET]["A"])
    assert "De Texto/CSV" in guide and "Ctrl+Alt+V" in guide


def test_empty_template_is_refused_with_a_clear_message(tmp_path) -> None:
    result = pm.validate_parameters(pm.write_template(tmp_path / pm.TEMPLATE_NAME))
    assert not result.valid and result.problems == ["A planilha não tem nenhuma linha de medidor."]


def test_valid_sheet_with_harmless_corrections(tmp_path) -> None:
    # Espaços, minúsculas, leitura como texto e 12,0 do Excel são corrigidos
    path = _sheet(tmp_path, [(" 00123a ", "b", "100", 200.0), ("X9", "A", 5, 5),
                             (None, None, None, None)])
    result = pm.validate_parameters(path)
    assert result.valid and result.problems == []
    table = result.table
    assert table.get("00123A") == pm.MeterParameters("B", 100, 200)
    assert table.get("X9") == pm.MeterParameters("A", 5, 5)
    assert table.state == "ativa (Parametros.xlsx)"


def test_columns_in_another_order_and_extra_columns(tmp_path) -> None:
    header = [pm.MAXIMUM, "Observação", pm.METER, pm.LAST, pm.CRITICALITY]
    result = pm.validate_parameters(_sheet(tmp_path, [(9, "x", "M1", 1, "B")], header))
    assert result.valid and result.table.get("M1") == pm.MeterParameters("B", 1, 9)


@pytest.mark.parametrize("row, fragment", [
    ((12345, "A", 1, 2), "está como número"),             # Z-b: zeros podem ter sumido
    (("M-1", "A", 1, 2), "só letras e números"),
    (("M1", "C", 1, 2), "use A ou B"),
    (("M1", "A", "1.000", 2), "número inteiro"),
    (("M1", "A", 1.5, 2), "número inteiro"),
    (("M1", "A", -1, 2), "negativa"),
    (("M1", "A", 10, 2), "menor que"),
    (("M1", None, 1, 2), "em branco"),
])
def test_each_rule_points_to_line_and_column_without_value(tmp_path, row, fragment) -> None:
    result = pm.validate_parameters(_sheet(tmp_path, [row]))
    assert not result.valid
    message = " ".join(result.problems)
    assert fragment in message and "Linha 2" in message
    assert "12345" not in message and "M-1" not in message and "1.000" not in message


def test_repeated_meter_after_correction(tmp_path) -> None:
    result = pm.validate_parameters(_sheet(tmp_path, [("a1", "A", 1, 2), ("A1 ", "B", 1, 2)]))
    assert not result.valid and "Linha 3" in result.problems[0] and "linha 2" in result.problems[0]


def test_missing_column(tmp_path) -> None:
    result = pm.validate_parameters(_sheet(tmp_path, [("M1", "A", 1)], HEADER[:3]))
    assert result.problems == [f"Coluna ausente: {pm.MAXIMUM}. Veja a aba Instruções do modelo."]


def test_many_problems_are_summarized(tmp_path) -> None:
    result = pm.validate_parameters(_sheet(tmp_path, [(i, "A", 1, 2) for i in range(30)]))
    assert len(result.problems) == pm.MAX_LISTED_PROBLEMS + 1
    assert result.problems[-1] == "E mais 10 problema(s) do mesmo tipo."


def test_unreadable_file(tmp_path) -> None:
    path = tmp_path / "x.xlsx"
    path.write_bytes(b"isto nao e uma planilha")
    result = pm.validate_parameters(path)
    assert not result.valid and "Não foi possível abrir" in result.problems[0]
    with pytest.raises(pm.ParametersFileError, match="inválida"):
        pm.load_parameters(path)


# ---------------------------------------------------------------------
# Regras do pipeline: filtro (item 9) e validador 13.4
# ---------------------------------------------------------------------

TABLE = pm.ParametersTable("p.xlsx", {"A1": pm.MeterParameters("B", 100, 200),
                                      "C1": pm.MeterParameters("A", 0, 999)})
APPROVED = ControlRow("f.jpg", "A1", None, 150, Status.APPROVED, None, MeterType.CYCLOMETRIC)


def test_filter_keeps_listed_meters_and_skips_without_table() -> None:
    assert pm.filter_row("f.jpg", "A1", TABLE) is None
    assert pm.filter_row("f.jpg", "ZZ", None) is None
    row = pm.filter_row("f.jpg", "ZZ", TABLE, MeterType.DIGITAL)
    assert (row.status, row.reason, row.destination) == (
        Status.NOT_PROCESSED, Reason.NOT_IN_PARAMETERS, None)  # fica na origem
    assert row.meter_type is MeterType.DIGITAL


@pytest.mark.parametrize("reading, expected", [(150, Status.APPROVED), (100, Status.APPROVED),
                                               (200, Status.APPROVED), (99, Status.NEEDS_REVIEW),
                                               (201, Status.NEEDS_REVIEW)])
def test_reading_range_is_inclusive(reading, expected) -> None:
    from dataclasses import replace
    out = pm.validate_row(replace(APPROVED, reading=reading), "A1", TABLE)
    assert out.status is expected
    if expected is Status.NEEDS_REVIEW:
        assert out.reason is Reason.OUT_OF_PARAMETERS and out.reading == reading


def test_high_criticality_wins_and_keeps_the_fields() -> None:
    from dataclasses import replace
    row = replace(APPROVED, meter_number="C1", reading=5000)  # fora da faixa e criticidade A
    out = pm.validate_row(row, "C1", TABLE)
    assert (out.status, out.reason, out.reading) == (Status.NEEDS_REVIEW,
                                                     Reason.HIGH_CRITICALITY, 5000)


def test_validator_never_touches_rows_that_are_not_approved() -> None:
    review = ControlRow("f.jpg", None, None, None, Status.NEEDS_REVIEW, Reason.LOW_CONFIDENCE)
    assert pm.validate_row(review, "C1", TABLE) is review
    assert pm.validate_row(APPROVED, "A1", None) is APPROVED
