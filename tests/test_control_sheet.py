"""Testes da planilha de controle (só linhas sintéticas, em pasta temporária)."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from openpyxl import load_workbook

from meter_reader import control_sheet as cs
from meter_reader.contracts import (REJECTION_CORRUPTED, TRIAGE_REJECTIONS, ControlRow,
                                    MeterType, Reason, Review, Status, wrong_function)

REVIEW = ControlRow("b.jpg", None, None, None, Status.NEEDS_REVIEW, Reason.LOW_CONFIDENCE,
                    MeterType.CYCLOMETRIC)
APPROVED = ControlRow("a.jpg", "00123A", "03", 4567, Status.APPROVED, None, MeterType.DIGITAL)
WRONG_FN = ControlRow("c.jpg", "A1", wrong_function("103"), 12,
                      Status.NEEDS_REVIEW, Reason.WRONG_FUNCTION, MeterType.DIGITAL)
CORRUPTED = ControlRow.rejected("d.jpg", REJECTION_CORRUPTED)
OTHER = ControlRow.rejected("e.jpg", TRIAGE_REJECTIONS["outros"])
VERIFIED = ControlRow("f.jpg", "B2", None, 89, Status.APPROVED, None, MeterType.CYCLOMETRIC,
                      Review.VERIFIED)
ROWS = [APPROVED, REVIEW, WRONG_FN, CORRUPTED, OTHER, VERIFIED]


def _record(kind=cs.RunKind.FULL, hour=10) -> cs.ExecutionRecord:
    return cs.ExecutionRecord(datetime(2026, 11, 10, hour, 0, 0), kind, "CPU",
                              "triagem C4 ee4fc0309027; leitura provisorio",
                              cs.PARAMETERS_DISABLED, 6, 238.4,
                              "Processador de teste; 8 núcleos lógicos; 16 GB de RAM", 4,
                              "7 na CPU + 2 na GPU")


def test_file_name_uses_batch_date() -> None:
    assert cs.control_file_name(date(2026, 5, 20)) == "Controle_20052026.xlsx"


def test_round_trip_keeps_every_field(tmp_path) -> None:
    path = tmp_path / "Controle_20052026.xlsx"
    cs.write_control(path, ROWS, [_record()])
    rows, executions = cs.read_control(path)
    assert rows == ROWS
    assert executions == [_record()]


def test_cells_follow_spec_text(tmp_path) -> None:
    path = tmp_path / "c.xlsx"
    cs.write_control(path, ROWS, [_record()])
    wb = load_workbook(path)
    assert wb.sheetnames == ["Controle", "Execução"]
    control = list(wb["Controle"].iter_rows(values_only=True))
    assert control[0] == cs.CONTROL_COLUMNS
    # Aprovada automática: motivo e revisão vazios; número como texto, com zeros à esquerda
    assert control[1] == ("a.jpg", "Digital", "00123A", "03", 4567, "Processada com sucesso",
                          None, None)
    # Rejeitada: sem tipo (N.A.) e campos extraídos com o texto NAN
    assert control[4] == ("d.jpg", "N.A.", "NAN", "NAN", "NAN", "Rejeitada - Corrompida",
                          "Arquivo corrompido ou vazio", None)
    # Verificada por uma pessoa (R-a)
    assert control[6][1] == "Ciclométrico" and control[6][7] == "Verificada manualmente"
    execution = list(wb["Execução"].iter_rows(values_only=True))
    assert execution[0] == cs.EXECUTION_COLUMNS
    assert execution[1][1:] == ("completo", "CPU", "triagem C4 ee4fc0309027; leitura provisorio",
                                "desativada", 6, 238.4,
                                "Processador de teste; 8 núcleos lógicos; 16 GB de RAM", 4,
                                "7 na CPU + 2 na GPU")


def test_merge_replaces_in_place_and_appends() -> None:
    new_b = ControlRow.rejected("b.jpg", TRIAGE_REJECTIONS["multiplos"])
    new_g = ControlRow.rejected("g.jpg", TRIAGE_REJECTIONS["indeterminado"])
    merged = cs.merge_rows(ROWS, [new_g, new_b])
    assert [r.photo_name for r in merged] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg",
                                              "f.jpg", "g.jpg"]
    assert merged[1] == new_b and merged[6] == new_g
    assert merged[0] is APPROVED  # linhas não reprocessadas ficam intactas


def test_merge_refuses_repeated_photo() -> None:
    with pytest.raises(ValueError, match="repetida"):
        cs.merge_rows([], [REVIEW, REVIEW])


def test_save_full_then_complementary(tmp_path) -> None:
    path = tmp_path / "c.xlsx"
    cs.save_control(path, ROWS, _record())
    new_b = ControlRow.rejected("b.jpg", TRIAGE_REJECTIONS["outros"])
    cs.save_control(path, [new_b], _record(cs.RunKind.COMPLEMENTARY, hour=11))
    rows, executions = cs.read_control(path)
    assert rows == [APPROVED, new_b, WRONG_FN, CORRUPTED, OTHER, VERIFIED]
    assert [e.kind for e in executions] == [cs.RunKind.FULL, cs.RunKind.COMPLEMENTARY]


def test_kind_must_match_existing_file(tmp_path) -> None:
    path = tmp_path / "c.xlsx"
    with pytest.raises(cs.ControlFileError, match="complementar"):
        cs.save_control(path, ROWS, _record(cs.RunKind.COMPLEMENTARY))
    cs.save_control(path, ROWS, _record())
    with pytest.raises(cs.ControlFileError, match="complementar"):
        cs.save_control(path, ROWS, _record())


def test_excel_edits_are_accepted(tmp_path) -> None:
    # Leitura digitada como 12.0 e linha em branco deixada pelo Excel
    path = tmp_path / "c.xlsx"
    cs.write_control(path, [WRONG_FN], [_record()])
    wb = load_workbook(path)
    wb["Controle"]["E2"] = 12.0
    wb["Controle"].append([None] * len(cs.CONTROL_COLUMNS))
    wb.save(path)
    assert cs.read_control(path)[0] == [WRONG_FN]


@pytest.mark.parametrize("cell, value", [("F3", "Aprovada"), ("E3", "doze"),
                                         ("G2", "Confiança baixa"), ("A3", "a.jpg"),
                                         ("B2", "Analógico"), ("B2", ""),
                                         ("H3", "Conferida"), ("H3", "Verificada manualmente"),
                                         ("B4", "Digital")])
def test_invalid_cell_points_to_line_without_value(tmp_path, cell, value) -> None:
    # H3: revisão de aprovada numa linha em verificação; B4: tipo numa corrompida
    path = tmp_path / "c.xlsx"
    cs.write_control(path, [APPROVED, WRONG_FN, CORRUPTED], [_record()])
    wb = load_workbook(path)
    wb["Controle"][cell] = value
    wb.save(path)
    with pytest.raises(cs.ControlFileError) as info:
        cs.read_control(path)
    message = str(info.value)
    if value:
        assert value not in message
    assert "linha" in message or "repetido" in message


def test_changed_header_is_refused(tmp_path) -> None:
    path = tmp_path / "c.xlsx"
    cs.write_control(path, ROWS, [_record()])
    wb = load_workbook(path)
    wb["Controle"]["C1"] = "Medidor"
    wb.save(path)
    with pytest.raises(cs.ControlFileError, match="cabeçalho"):
        cs.read_control(path)


def test_locked_file_keeps_original(tmp_path, monkeypatch) -> None:
    # Simula a planilha aberta no Excel: a troca final falha
    path = tmp_path / "c.xlsx"
    cs.write_control(path, ROWS, [_record()])
    before = path.read_bytes()

    def locked(src, dst):
        raise PermissionError

    monkeypatch.setattr(cs.os, "replace", locked)
    with pytest.raises(cs.ControlFileError, match="aberta"):
        cs.write_control(path, [REVIEW], [_record()])
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]  # nenhum temporário deixado


_VALID_RECORD = dict(timestamp=datetime(2026, 1, 1), kind=cs.RunKind.FULL, profile="CPU",
                     model_versions="v", parameters="desativada", images=10,
                     ms_per_image=100.0, machine="m", threads=4)


@pytest.mark.parametrize("field, value", [("profile", "TPU"), ("model_versions", ""),
                                          ("parameters", "ativa"), ("parameters", "sim"),
                                          ("images", -1), ("images", 1.5), ("threads", True),
                                          ("ms_per_image", -0.1), ("ms_per_image", "rápido"),
                                          ("machine", ""), ("workers", ""),
                                          ("workers", 3)])
def test_execution_record_vocabulary(field, value) -> None:
    kwargs = dict(_VALID_RECORD)
    kwargs[field] = value
    with pytest.raises(ValueError):
        cs.ExecutionRecord(**kwargs)


def test_gpu_fallback_profile_is_accepted() -> None:
    for profile in ("CPU e GPU", "GPU com retorno à CPU"):
        record = cs.ExecutionRecord(**{**_VALID_RECORD, "profile": profile,
                                       "workers": "6 na CPU + 1 na GPU"})
        assert record.profile == profile


def test_parameters_active_with_file_name() -> None:
    cs.ExecutionRecord(**{**_VALID_RECORD, "profile": "GPU",
                          "parameters": "ativa (Parametros.xlsx)"})


def test_corrupted_file_gives_a_readable_error(tmp_path) -> None:
    path = tmp_path / "c.xlsx"
    path.write_bytes(b"isto nao e uma planilha")
    with pytest.raises(cs.ControlFileError, match="Não foi possível abrir"):
        cs.read_control(path)
