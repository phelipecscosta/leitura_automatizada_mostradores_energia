"""Testes da pasta de trabalho (somente pastas temporárias)."""

from __future__ import annotations

from pathlib import Path

import pytest

from meter_reader.config import DATA_DIR_VAR, WORK_DIR_VAR, ConfigError, get_work_dir


@pytest.fixture
def clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isola o teste: sem as variáveis reais e sem achar o .env do repositório."""
    monkeypatch.delenv(WORK_DIR_VAR, raising=False)
    monkeypatch.delenv(DATA_DIR_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_work_dir_from_environment(clean_env: Path, monkeypatch) -> None:
    work = clean_env / "trabalho"
    work.mkdir()
    monkeypatch.setenv(WORK_DIR_VAR, str(work))
    assert get_work_dir() == work.resolve()


def test_work_dir_missing_variable(clean_env: Path) -> None:
    with pytest.raises(ConfigError):
        get_work_dir()


def test_work_dir_nonexistent_folder(clean_env: Path, monkeypatch) -> None:
    monkeypatch.setenv(WORK_DIR_VAR, str(clean_env / "inexistente"))
    with pytest.raises(ConfigError):
        get_work_dir()


def test_work_dir_inside_git_repository_is_rejected(clean_env: Path, monkeypatch) -> None:
    # Decisão 1 da T1.7: o manifesto nunca pode cair dentro de um repositório
    repo = clean_env / "repositorio"
    (repo / ".git").mkdir(parents=True)
    (repo / "trabalho").mkdir()
    monkeypatch.setenv(WORK_DIR_VAR, str(repo / "trabalho"))
    with pytest.raises(ConfigError, match="repositório"):
        get_work_dir()


def test_work_dir_inside_data_dir_is_rejected(clean_env: Path, monkeypatch) -> None:
    data = clean_env / "dados"
    (data / "trabalho").mkdir(parents=True)
    monkeypatch.setenv(DATA_DIR_VAR, str(data))
    monkeypatch.setenv(WORK_DIR_VAR, str(data / "trabalho"))
    with pytest.raises(ConfigError, match="dados"):
        get_work_dir()


def test_real_work_dir_is_valid() -> None:
    # Integração: pulado quando a pasta de trabalho não está configurada
    try:
        work = get_work_dir()
    except ConfigError:
        pytest.skip("Pasta de trabalho não configurada neste ambiente.")
    assert work.is_dir()



# ---------------------------------------------------------------------
# Raiz de saída e artefato da triagem (ET4d)
# ---------------------------------------------------------------------

from meter_reader.config import (OUTPUT_DIR_VAR, TRIAGE_ARTIFACT_VAR,  # noqa: E402
                                 get_output_dir, get_triage_artifact)


@pytest.fixture
def clean_output_env(clean_env: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv(OUTPUT_DIR_VAR, raising=False)
    monkeypatch.delenv(TRIAGE_ARTIFACT_VAR, raising=False)
    return clean_env


def test_output_dir_from_environment(clean_output_env: Path, monkeypatch) -> None:
    out = clean_output_env / "Imagens processadas"
    out.mkdir()
    monkeypatch.setenv(OUTPUT_DIR_VAR, str(out))
    assert get_output_dir() == out.resolve()


def test_output_dir_missing_or_nonexistent(clean_output_env: Path, monkeypatch) -> None:
    with pytest.raises(ConfigError, match="não definida"):
        get_output_dir()
    monkeypatch.setenv(OUTPUT_DIR_VAR, str(clean_output_env / "inexistente"))
    with pytest.raises(ConfigError, match="inexistente"):
        get_output_dir()


def test_output_dir_inside_git_repository_is_rejected(clean_output_env: Path,
                                                      monkeypatch) -> None:
    # Fotos, planilhas e listas com nomes reais nunca podem cair num repositório
    repo = clean_output_env / "repositorio"
    (repo / ".git").mkdir(parents=True)
    (repo / "saida").mkdir()
    monkeypatch.setenv(OUTPUT_DIR_VAR, str(repo / "saida"))
    with pytest.raises(ConfigError, match="repositório"):
        get_output_dir()


def test_output_dir_inside_data_dir_is_rejected(clean_output_env: Path, monkeypatch) -> None:
    data = clean_output_env / "dados"
    (data / "saida").mkdir(parents=True)
    monkeypatch.setenv(DATA_DIR_VAR, str(data))
    monkeypatch.setenv(OUTPUT_DIR_VAR, str(data / "saida"))
    with pytest.raises(ConfigError, match="dados"):
        get_output_dir()


def test_triage_artifact_must_be_a_file(clean_output_env: Path, monkeypatch) -> None:
    artifact = clean_output_env / "triagem.pt"
    monkeypatch.setenv(TRIAGE_ARTIFACT_VAR, str(artifact))
    with pytest.raises(ConfigError, match="inexistente"):
        get_triage_artifact()
    artifact.write_bytes(b"x")
    assert get_triage_artifact() == artifact.resolve()


def test_reader_artifact_must_be_a_file(clean_output_env: Path, monkeypatch) -> None:
    from meter_reader.config import READER_ARTIFACT_VAR, get_reader_artifact

    artifact = clean_output_env / "leitor.pt"
    monkeypatch.setenv(READER_ARTIFACT_VAR, str(artifact))
    with pytest.raises(ConfigError, match="inexistente"):
        get_reader_artifact()
    artifact.write_bytes(b"x")
    assert get_reader_artifact() == artifact.resolve()



# ---------------------------------------------------------------------
# Configuração gravada pelo instalador (ET9, T9.2)
# ---------------------------------------------------------------------

from meter_reader.config import (CONFIG_DIR_VAR, INSTALL_CONFIG_FILE,  # noqa: E402
                                 config_dir)


def _write_installed(folder: Path, **values: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"{key}={value}" for key, value in values.items()]
    (folder / INSTALL_CONFIG_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_installed_configuration_is_read(clean_output_env: Path, monkeypatch) -> None:
    output = clean_output_env / "Imagens processadas"
    output.mkdir()
    settings = clean_output_env / "config"
    monkeypatch.setenv(CONFIG_DIR_VAR, str(settings))
    _write_installed(settings, METER_READER_OUTPUT_DIR=output)
    assert config_dir() == settings
    assert get_output_dir() == output.resolve()


def test_installed_configuration_accepts_accents(clean_output_env: Path, monkeypatch) -> None:
    # O instalador grava em UTF-8; pastas do Windows têm acentos ("Usuários", "Saída")
    output = clean_output_env / "Usuários" / "Saída"
    output.mkdir(parents=True)
    settings = clean_output_env / "config"
    monkeypatch.setenv(CONFIG_DIR_VAR, str(settings))
    _write_installed(settings, METER_READER_OUTPUT_DIR=output)
    assert get_output_dir() == output.resolve()


def test_dev_env_file_wins_over_installed(clean_output_env: Path, monkeypatch) -> None:
    # Prioridade: ambiente > .env da pasta de execução > configuracao.env
    dev, installed = clean_output_env / "dev", clean_output_env / "instalado"
    dev.mkdir()
    installed.mkdir()
    (clean_output_env / ".env").write_text(f"METER_READER_OUTPUT_DIR={dev}\n", encoding="utf-8")
    settings = clean_output_env / "config"
    monkeypatch.setenv(CONFIG_DIR_VAR, str(settings))
    _write_installed(settings, METER_READER_OUTPUT_DIR=installed)
    assert get_output_dir() == dev.resolve()


def test_environment_wins_over_installed(clean_output_env: Path, monkeypatch) -> None:
    env_dir, installed = clean_output_env / "ambiente", clean_output_env / "instalado"
    env_dir.mkdir()
    installed.mkdir()
    settings = clean_output_env / "config"
    monkeypatch.setenv(CONFIG_DIR_VAR, str(settings))
    _write_installed(settings, METER_READER_OUTPUT_DIR=installed)
    monkeypatch.setenv(OUTPUT_DIR_VAR, str(env_dir))
    assert get_output_dir() == env_dir.resolve()


def test_missing_configuration_message_mentions_reinstall(clean_output_env: Path) -> None:
    with pytest.raises(ConfigError, match="reinstale o NeoVision"):
        get_output_dir()



def test_installed_configuration_with_bom(clean_output_env: Path, monkeypatch) -> None:
    # O Inno Setup grava UTF-8 com BOM; sem tratá-lo, a primeira variável ficaria
    # com um caractere invisível no nome e não seria encontrada
    output = clean_output_env / "Imagens processadas"
    output.mkdir()
    settings = clean_output_env / "config"
    settings.mkdir()
    monkeypatch.setenv(CONFIG_DIR_VAR, str(settings))
    (settings / INSTALL_CONFIG_FILE).write_text(f"METER_READER_OUTPUT_DIR={output}\n",
                                                encoding="utf-8-sig")
    assert get_output_dir() == output.resolve()
