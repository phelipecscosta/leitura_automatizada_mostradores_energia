"""Testes da Api da janela sem abrir a janela (T8.4b), com motor falso."""

from __future__ import annotations

import pytest
from engine_fakes import BASE_NAME, fake_engine, make_lot
from openpyxl import Workbook

from meter_reader.config import DATA_DIR_VAR
from meter_reader.parameters import COLUMNS
from meter_reader.ui.app import Api


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_DIR_VAR, raising=False)
    photos, out = make_lot(tmp_path)
    monkeypatch.setattr("meter_reader.service.measure",
                        lambda cpu, gpu, plan, images: 10.0 / max(1, plan.cpu_workers))
    return Api(fake_engine(tmp_path / "config"), out), photos, out


def _wait(api):
    api._task.wait(30)
    return api.task_state()


def test_check_lot_reports_validity_and_previous_run(api_env) -> None:
    api, photos, _ = api_env
    checked = api.check_lot(str(photos / BASE_NAME))
    assert (checked["ok"], checked["lot"], checked["processed"]) == (True, "20052026", False)
    assert checked["message"].startswith("Este lote já foi processado anteriormente.")
    bad = photos / "BaseExtracao_21052026_Dia.csv"
    bad.write_text("cabecalho errado\n", encoding="utf-8")
    checked = api.check_lot(str(bad))
    assert checked["ok"] is False and "Cabeçalho" in checked["error"]


def test_full_analysis_returns_the_feedback_cards(api_env) -> None:
    api, photos, out = api_env
    assert api.start_analysis(str(photos), str(photos / BASE_NAME), None, False)
    state = _wait(api)
    assert state["error"] is None and not state["running"]
    result = state["result"]
    assert result["message"] == "Processamento concluído."
    cards = {c["label"]: c["count"] for c in result["cards"]}
    assert cards["Imagens lidas"] == "4" and result["needs_review"] == 2
    assert "CPU" in result["performance"]
    assert api.check_lot(str(photos / BASE_NAME))["processed"] is True  # agora tem planilha
    assert (out / "20052026" / "Controle_20052026.xlsx").exists()


def test_errors_are_readable_and_carry_no_values(api_env) -> None:
    api, photos, _ = api_env
    api.start_analysis(str(photos / "nao_existe"), str(photos / BASE_NAME), None, False)
    state = _wait(api)
    assert state["error"] == "A pasta das fotos não existe."


def test_cancel_reports_nothing_written(api_env) -> None:
    api, photos, out = api_env
    api._task.cancel()  # o pedido chega antes do início
    api.start_analysis(str(photos), str(photos / BASE_NAME), None, False)
    api.cancel_task()
    state = _wait(api)
    assert state["cancelled"] is True and "Nada foi gravado" in state["error"]
    assert not (out / "20052026" / "Controle_20052026.xlsx").exists()


def test_parameters_check_lists_problems(api_env, tmp_path) -> None:
    api, _, _ = api_env
    wb = Workbook()
    wb.active.title = "Parâmetros"
    wb.active.append(COLUMNS)
    wb.active.append([12345, "A", 1, 2])
    path = tmp_path / "P.xlsx"
    wb.save(path)
    checked = api.check_parameters(str(path))
    assert checked["valid"] is False and checked["name"] == "P.xlsx"
    assert "está como número" in checked["problems"][0]


def test_open_control_without_a_run_is_false(api_env) -> None:
    api, _, _ = api_env
    assert api.open_control() is False


class FakeWindow:
    """Janela falsa: devolve o caminho escolhido e guarda a pasta inicial pedida."""

    def __init__(self, answer):
        self.answer, self.directories = answer, []

    def create_file_dialog(self, kind, directory="", **kwargs):
        self.directories.append(directory)
        return (self.answer,)


def test_dialogs_open_in_the_last_folder_used(tmp_path) -> None:
    photos = tmp_path / "fotos"
    photos.mkdir()
    from meter_reader.ui.folder_dialog import FolderDialogError

    def no_native(*args):  # força o diálogo da pywebview, também no Windows
        raise FolderDialogError("teste")

    api = Api(output_root=tmp_path / "saida", settings_dir=lambda: tmp_path / "config",
              folder_dialog=no_native)
    api._window = FakeWindow(str(photos))
    assert api.pick_folder() == str(photos)
    api._window = FakeWindow(str(photos / "BaseExtracao_20052026_Dia.csv"))
    api.pick_extraction_file()
    assert api._window.directories == [str(photos)]  # abriu onde estavam as fotos


def test_brand_logo_comes_from_the_local_folder(tmp_path) -> None:
    api = Api(output_root=tmp_path, brand_dir=lambda: tmp_path / "marca")
    assert api.brand() == {"client_logo": None}
    (tmp_path / "marca").mkdir()
    (tmp_path / "marca" / "logo_cliente.png").write_bytes(b"png")
    assert api.brand()["client_logo"] == "data:image/png;base64,cG5n"


def test_result_view_has_groups_paths_and_total_time(api_env) -> None:
    api, photos, out = api_env
    api.start_analysis(str(photos), str(photos / BASE_NAME), None, False)
    result = _wait(api)["result"]
    groups = {g["label"]: g["count"] for g in result["groups"]}
    assert groups == {"Aprovadas": 0, "Precisam de verificação": 2, "Rejeitadas": 2,
                      "Não processadas (fora dos Parâmetros)": 0}
    assert result["sheet_path"].endswith("Controle_20052026.xlsx")
    assert result["lot_path"] == str(out / "20052026")
    assert (result["sheet_action"], result["parameters_active"]) == ("gerada", False)
    assert "Tempo total do lote:" in result["performance"]


def test_duration_text() -> None:
    from meter_reader.ui.app import duration_text
    assert [duration_text(s) for s in (48.4, 125, 3720)] == ["48 s", "2 min 05 s", "1 h 02 min"]


def test_show_control_without_a_run_is_false(api_env) -> None:
    api, _, _ = api_env
    assert api.show_control() is False


def test_overview_sums_lots_after_processing(api_env) -> None:
    # Situação acumulada (T9.10): sem lotes, mensagem própria; depois de um
    # processamento, a soma é a mesma do resultado dele
    api, photos, out = api_env
    empty = api.overview()
    assert empty["title"] == "Nenhum lote processado ainda" and empty["lots"] == []
    api.start_analysis(str(photos), str(photos / BASE_NAME), None, False)
    run = _wait(api)["result"]
    after = api.overview()
    assert after["title"].startswith("Situação acumulada da pasta (1 lote)")
    assert after["total"] == run["total"] and len(after["lots"]) == 1
    assert after["needs_review"] == run["needs_review"]
    assert after["lots"][0]["review"] == str(run["needs_review"])


def test_overview_reports_configuration_error(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("METER_READER_OUTPUT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)  # nenhum .env encontrado
    assert "error" in Api().overview()
