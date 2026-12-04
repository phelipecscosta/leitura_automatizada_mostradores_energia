"""Testes do comando de linha (o trabalho está no serviço; ver test_service.py)."""

from __future__ import annotations

import pytest
from engine_fakes import BASE_NAME, FakeReaderModel, make_lot, noise_image

from meter_reader import cli, service
from meter_reader.config import DATA_DIR_VAR
from meter_reader.control_sheet import read_control
from meter_reader.reading import ArtifactReader
from meter_reader.service import Engine, Stages


@pytest.fixture
def configured(tmp_path, monkeypatch):
    """Lote sintético, saída temporária e motor com o leitor real sobre um modelo falso."""
    monkeypatch.delenv(DATA_DIR_VAR, raising=False)
    photos, out = make_lot(tmp_path)
    from engine_fakes import FakeDetector, FakeTriage

    def load(device):
        return Stages(FakeTriage(), FakeDetector(), ArtifactReader(FakeReaderModel(), "falso"))

    engine = Engine(load, "triagem teste; detector teste", gpu=lambda: None,
                    directory=lambda: tmp_path / "config")
    monkeypatch.setattr(cli, "get_output_dir", lambda: out)
    monkeypatch.setattr(cli, "build_engine", lambda: engine)
    monkeypatch.setattr(service, "measure",
                        lambda cpu, gpu, plan, images: 10.0 / plan.cpu_workers)
    return photos, out


def _argv(photos, *extra):
    return ["analisar", "--fotos", str(photos), "--base", str(photos / BASE_NAME), *extra]


def test_main_success_then_already_processed(configured, capsys) -> None:
    photos, out = configured
    assert cli.main(_argv(photos)) == cli.EXIT_OK
    printed = capsys.readouterr().out
    assert "Processamento concluído." in printed and "Plano: CPU" in printed
    assert "Perfil: CPU" in printed
    noise_image(photos / "nova.jpg")
    assert cli.main(_argv(photos)) == cli.EXIT_ALREADY_PROCESSED
    assert "--complementar" in capsys.readouterr().err
    assert cli.main(_argv(photos, "--complementar")) == cli.EXIT_OK


def test_main_uses_the_real_reader_table(configured, capsys) -> None:
    photos, out = configured
    assert cli.main(_argv(photos)) == cli.EXIT_OK
    rows, executions = read_control(out / "20052026" / "Controle_20052026.xlsx")
    assert executions[0].model_versions.endswith("leitura falso")
    reasons = {r.photo_name: r.reason.value for r in rows if r.reason is not None}
    assert reasons["medidor1.jpg"] == "Número do medidor não localizado"


def test_main_input_error_exit_code(configured, capsys) -> None:
    photos, _ = configured
    (photos / BASE_NAME).write_text("cabecalho errado\n", encoding="utf-8")
    assert cli.main(_argv(photos)) == cli.EXIT_INPUT
    assert capsys.readouterr().err.startswith("Erro: Cabeçalho")


def test_main_config_error_exit_code(tmp_path, monkeypatch, capsys) -> None:
    photos, _ = make_lot(tmp_path)

    def missing():
        raise cli.ConfigError("Variável METER_READER_OUTPUT_DIR não definida.")

    monkeypatch.setattr(cli, "get_output_dir", missing)
    assert cli.main(_argv(photos)) == cli.EXIT_INPUT
    assert "não definida" in capsys.readouterr().err


def test_forcing_gpu_without_gpu_is_an_input_error(configured, capsys) -> None:
    photos, _ = configured
    assert cli.main(_argv(photos, "--perfil", "gpu")) == cli.EXIT_INPUT
    assert "GPU" in capsys.readouterr().err


def test_calibrate_command(configured, capsys) -> None:
    assert cli.main(["calibrar"]) == cli.EXIT_OK
    assert "Plano gravado: CPU" in capsys.readouterr().out


def test_parameters_state_goes_to_execution_and_feedback(configured, tmp_path) -> None:
    from openpyxl import Workbook

    from meter_reader.parameters import COLUMNS
    photos, out = configured
    wb = Workbook()
    wb.active.title = "Parâmetros"
    wb.active.append(COLUMNS)
    wb.active.append(["A1", "B", 0, 99])
    sheet = tmp_path / "Parametros.xlsx"
    wb.save(sheet)
    assert cli.main(_argv(photos, "--parametros", str(sheet))) == cli.EXIT_OK
    rows, executions = read_control(out / "20052026" / "Controle_20052026.xlsx")
    assert executions[0].parameters == "ativa (Parametros.xlsx)"
    assert (photos / "medidor2.JPG").exists()  # A2 fora da planilha: fica na origem
    assert {r.photo_name: r.status.value for r in rows}["medidor2.JPG"] == "Não processada"


def test_template_command(tmp_path) -> None:
    target = tmp_path / "Modelo.xlsx"
    assert cli.main(["modelo-parametros", "--saida", str(target)]) == cli.EXIT_OK
    assert target.exists()


def test_invalid_parameters_stop_before_anything(configured, capsys) -> None:
    photos, _ = configured
    bad = photos.parent / "Parametros.xlsx"
    bad.write_bytes(b"nao e planilha")
    assert cli.main(_argv(photos, "--parametros", str(bad))) == cli.EXIT_INPUT
    assert "Parâmetros inválida" in capsys.readouterr().err
    assert (photos / "medidor1.jpg").exists()



def test_module_entry_point_returns_exit_code(tmp_path) -> None:
    # O instalador chama python -m meter_reader.cli (T9.5): o código de saída precisa
    # chegar ao processo, e não ser descartado
    import subprocess
    import sys as _sys
    target = tmp_path / "modelo.xlsx"
    ok = subprocess.run([_sys.executable, "-m", "meter_reader.cli", "modelo-parametros",
                         "--saida", str(target)], capture_output=True)
    assert ok.returncode == 0 and target.is_file()
    bad = subprocess.run([_sys.executable, "-m", "meter_reader.cli", "comando-inexistente"],
                         capture_output=True)
    assert bad.returncode != 0
