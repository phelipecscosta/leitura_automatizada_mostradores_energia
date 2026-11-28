"""Testes das regras do ensaio do MVP (T8.7), com dados sintéticos."""

from __future__ import annotations

from openpyxl import Workbook

from training import mvp_rehearsal as mr


def _row(status, reason="", reading="10", meter="A1"):
    return {"Tipo do medidor": "Digital", "Numero do medidor": meter, "Funcao": "03",
            "Posicao do medidor lida": reading, "Status": status, "Motivo": reason}


def test_compare_counts_only_and_skips_unknown_columns() -> None:
    left = {"f1": _row(mr.APPROVED), "f2": _row(mr.APPROVED), "f3": _row(mr.APPROVED)}
    right = {"f1": _row(mr.APPROVED), "f2": _row(mr.NEEDS_REVIEW, mr.HIGH_CRITICALITY),
             "f4": _row(mr.APPROVED)}
    right["f1"]["Tipo do medidor"] = None  # a previsão não sabe: não conta
    result = mr.compare(left, right)
    assert (result["comparadas"], result["so_na_primeira"], result["so_na_segunda"]) == (2, 1, 1)
    assert result["fotos_com_divergencia"] == 1
    assert result["divergencias_por_coluna"] == {"Status": 1, "Motivo": 1}
    assert result["status_primeira_para_segunda"] == {
        f"{mr.APPROVED} -> {mr.NEEDS_REVIEW}": 1}


def test_old_sheet_without_the_new_columns_is_compared_on_the_common_ones() -> None:
    old = {"f1": {k: v for k, v in _row(mr.APPROVED).items() if k != "Tipo do medidor"}}
    assert mr.compare(old, {"f1": _row(mr.APPROVED)})["colunas"] == [
        "Numero do medidor", "Funcao", "Posicao do medidor lida", "Status", "Motivo"]


def test_prediction_applies_filter_criticality_and_range() -> None:
    rows = {"omit": _row(mr.APPROVED), "crit": _row(mr.APPROVED), "out": _row(mr.APPROVED),
            "ok": _row(mr.APPROVED), "review": _row(mr.NEEDS_REVIEW, "Confiança baixa"),
            "other": _row("Rejeitada - Outros", "Não é medidor"),
            "amb": _row(*mr.AMBIGUOUS)}
    meters = {"omit": "M0", "crit": "M1", "out": "M2", "ok": "M3", "review": "M1",
              "other": "M9", "amb": "M8"}
    table = {"M1": ("A", 0, 100), "M2": ("B", 11, 50), "M3": ("B", 0, 100)}
    expected = mr.predict(rows, meters, table)
    assert (expected["omit"]["Status"], expected["omit"]["Posicao do medidor lida"]) == (
        mr.NOT_PROCESSED, mr.NAN)
    assert expected["omit"]["Tipo do medidor"] is None
    assert expected["crit"]["Motivo"] == mr.HIGH_CRITICALITY
    assert expected["out"]["Motivo"] == mr.OUT_OF_PARAMETERS
    assert expected["ok"] == rows["ok"] and expected["review"] == rows["review"]
    assert expected["other"] == rows["other"]  # saiu antes do filtro
    assert expected["amb"]["Status"] is None   # ambígua: fica fora da comparação


def test_built_parameters_never_drop_an_ambiguous_meter() -> None:
    meters = {f"f{i}": f"M{i}" for i in range(200)}
    rows = {f"f{i}": _row(*mr.AMBIGUOUS) for i in range(200)}
    listed = {m for m, *_ in mr.build_parameters(rows, meters)}
    assert listed == set(meters.values())  # nenhum medidor ambíguo sai da planilha
    rows = {f"f{i}": _row(mr.APPROVED, reading="500") for i in range(200)}
    built = {m: rest for m, *rest in mr.build_parameters(rows, meters)}
    assert 0 < 200 - len(built) < 50                         # cerca de 10% fora
    assert any(c == "A" for c, *_ in built.values())
    assert any(last == 501 for _, last, _ in built.values())  # acima da leitura aprovada


def test_read_sheet_by_header(tmp_path) -> None:
    wb = Workbook()
    wb.active.title = "Controle"
    wb.active.append(["Foto do medidor", "Numero do medidor", "Posicao do medidor lida",
                      "Status", "Motivo"])
    wb.active.append(["a.jpg", "A1", 12.0, mr.APPROVED, None])
    wb.save(tmp_path / "c.xlsx")
    assert mr.read_sheet(tmp_path / "c.xlsx") == {"a.jpg": {
        "Foto do medidor": "a.jpg", "Numero do medidor": "A1", "Posicao do medidor lida": "12",
        "Status": mr.APPROVED, "Motivo": ""}}


def test_stage_of_points_to_the_first_difference() -> None:
    from meter_reader.detections import FieldRecord, PhotoRecord

    def record(box=(10.0, 10.0, 50.0, 30.0), text="123", meter_type="Digital"):
        field = FieldRecord(box, "display_digital", text, -0.1, True)
        return PhotoRecord("f.jpg", meter_type, field, field, "03", 0.9, True)

    assert mr.stage_of(record(), record()) == "mesma_caixa_mesma_leitura"
    assert mr.stage_of(record(), record(text="124")) == "mesma_caixa_leitura_muda"
    assert mr.stage_of(record(), record(box=(10.3, 10.0, 50.0, 30.0))) == \
        "caixa_deslocada_ate_0,5px_leitura_igual"
    assert mr.stage_of(record(), record(box=(13.0, 10.0, 50.0, 30.0), text="9")) == \
        "caixa_deslocada_mais_de_2px_leitura_muda"
    assert mr.stage_of(record(), record(meter_type="Ciclométrico")) == "tipo"
    assert mr.stage_of(None, record()) == "sem_registro_em_um_lado"
