"""Testes do serviço do motor (T8.4a), com estágios falsos e imagens sintéticas."""

from __future__ import annotations

import json
import threading
from datetime import datetime

import pytest
from engine_fakes import (BASE_NAME, HEADER, FakeDetector, FakeTriage, fake_engine,
                          fake_stages, make_lot, noise_image)

from meter_reader import service
from meter_reader.config import DATA_DIR_VAR
from meter_reader.control_sheet import RunKind, read_control
from meter_reader.detections import load_detections
from meter_reader.extraction import ExtractionFileError, read_extraction
from meter_reader.pipeline import ProvisionalReading
from meter_reader.service import RunPlan, Stages

PLAN = RunPlan(2, 0, 1)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_DIR_VAR, raising=False)
    photos, out = make_lot(tmp_path)
    return photos, out, fake_engine(tmp_path / "config")


def _run(env, complementary=False, **kwargs):
    photos, out, engine = env
    return service.analyze(photos, photos / BASE_NAME, complementary=complementary,
                           output_root=out, engine=engine, plan=kwargs.pop("plan", PLAN),
                           now=lambda: datetime(2026, 11, 10, 16), **kwargs)


# ---------------------------------------------------------------------
# Análise de um lote (antes no cli.py; mesmo comportamento)
# ---------------------------------------------------------------------


def test_full_run_moves_saves_and_reports(env) -> None:
    photos, out, _ = env
    result = _run(env)
    lot = out / "20052026"
    assert result.control_path == lot / "Controle_20052026.xlsx"
    assert result.kind is RunKind.FULL and result.profile == "CPU"
    assert (lot / "Verificar" / "medidor1.jpg").exists()
    assert (lot / "Verificar" / "medidor2.JPG").exists()
    assert (lot / "Rejeitadas" / "Outros" / "poste.jpg").exists()
    assert (lot / "Rejeitadas" / "Não listada" / "orfa.jpg").exists()
    assert [p.name for p in photos.iterdir()] == [BASE_NAME]
    rows, executions = read_control(result.control_path)
    assert [r.photo_name for r in rows] == ["medidor1.jpg", "medidor2.JPG", "orfa.jpg",
                                            "poste.jpg"]  # a ordem do nome, mesmo em paralelo
    record = executions[0]
    assert record.model_versions == "triagem C4 teste; detector teste; leitura provisorio"
    assert (record.images, record.workers, record.threads, record.profile) == (
        4, "2 na CPU", 1, "CPU")
    assert "núcleos lógicos" in record.machine
    assert "gerada" in result.feedback and "medidor1" not in result.feedback
    assert result.summary.total == 4
    system = lot / "Arquivos do sistema"
    assert (system / BASE_NAME).read_bytes() == (photos / BASE_NAME).read_bytes()
    assert sorted(load_detections(system / "Deteccoes_20052026.json")) == ["medidor1.jpg",
                                                                          "medidor2.JPG"]


def test_second_run_without_complementary_is_refused(env) -> None:
    photos, _, _ = env
    _run(env)
    noise_image(photos / "nova.jpg")
    with pytest.raises(service.AlreadyProcessedError, match="já foi processado"):
        _run(env)
    assert (photos / "nova.jpg").exists()


def test_complementary_run_keeps_previous_rows(env) -> None:
    photos, _, _ = env
    first = _run(env)
    noise_image(photos / "nova.jpg")
    second = _run(env, complementary=True)
    rows, executions = read_control(second.control_path)
    assert [r.photo_name for r in rows] == [r.photo_name for r in first.rows] + ["nova.jpg"]
    assert [e.kind for e in executions] == [RunKind.FULL, RunKind.COMPLEMENTARY]
    assert "atualizada" in second.feedback and len(second.rows) == 1


def test_complementary_without_previous_run_is_refused(env) -> None:
    with pytest.raises(service.InputError, match="complementar"):
        _run(env, complementary=True)


def test_invalid_base_touches_nothing(env) -> None:
    photos, out, _ = env
    (photos / BASE_NAME).write_text(HEADER + "\nA1;dez;NA;medidor1.jpg\n", encoding="utf-8")
    loads = []
    engine = fake_engine(photos.parent / "config", load=lambda d: loads.append(d))
    with pytest.raises(ExtractionFileError, match="Linha 2"):
        _run((photos, out, engine))
    assert loads == [] and list(out.iterdir()) == []  # os modelos nem são carregados
    assert len(list(photos.iterdir())) == 5


def test_source_inside_output_is_refused(env) -> None:
    photos, out, engine = env
    inside = out / "20052026" / "Verificar"
    inside.mkdir(parents=True)
    (inside / BASE_NAME).write_bytes((photos / BASE_NAME).read_bytes())
    with pytest.raises(service.InputError, match="pasta de saída"):
        _run((inside, out, engine))


def test_source_inside_original_base_is_refused(env, monkeypatch) -> None:
    photos, _, _ = env
    monkeypatch.setenv(DATA_DIR_VAR, str(photos.parent))
    with pytest.raises(service.InputError, match="somente leitura"):
        _run(env)


def test_folder_without_images_is_refused(env) -> None:
    photos, _, _ = env
    for p in photos.iterdir():
        if p.name != BASE_NAME:
            p.unlink()
    with pytest.raises(service.InputError, match="não contém imagens"):
        _run(env)


def test_move_failure_keeps_sheet_and_explains(env, monkeypatch) -> None:
    _, out, _ = env

    def broken(*args, **kwargs):
        raise OSError("disco cheio")

    monkeypatch.setattr(service.folders, "move_images", broken)
    with pytest.raises(service.InputError, match="complementar"):
        _run(env)
    assert (out / "20052026" / "Controle_20052026.xlsx").exists()


def test_cancel_writes_and_moves_nothing(env) -> None:
    photos, out, _ = env
    with pytest.raises(service.RunCancelled):
        _run(env, cancelled=lambda: True)
    assert list(out.iterdir()) == [] and len(list(photos.iterdir())) == 5


def test_progress_reports_every_photo(env) -> None:
    seen = []
    _run(env, progress=lambda done, message: seen.append((done, message)))
    photos_seen = [d for d, m in seen if m.startswith("Foto ")]
    assert sorted(photos_seen) == [1, 2, 3, 4]
    assert any("Carregando" in m for _, m in seen)


# ---------------------------------------------------------------------
# Paralelismo e retorno à CPU
# ---------------------------------------------------------------------


def test_parallel_and_hybrid_results_equal_sequential(env) -> None:
    photos, _, _ = env
    batch = read_extraction(photos / BASE_NAME)
    images = service.list_images(photos)
    one = service.process_lot(images, batch, RunPlan(1, 0, 1), fake_stages())
    many = service.process_lot(images, batch, RunPlan(4, 0, 1), fake_stages())
    hybrid = service.process_lot(images, batch, RunPlan(2, 1, 1), fake_stages(), fake_stages())
    gpu_only = service.process_lot(images, batch, RunPlan(0, 2, 1), None, fake_stages())
    for other in (many, hybrid, gpu_only):
        assert other[0] == one[0] and other[1] == one[1] and other[2] is False


def test_hybrid_uses_both_devices(env) -> None:
    photos, _, _ = env
    batch = read_extraction(photos / BASE_NAME)
    images = service.list_images(photos)
    seen = {"cpu": 0, "gpu": 0}
    lock = threading.Lock()

    class Counting(FakeTriage):
        def __init__(self, name):
            self.name = name

        def predict(self, path):
            import time
            with lock:
                seen[self.name] += 1
            time.sleep(0.02)  # dá tempo de os dois trabalhadores pegarem fotos
            return super().predict(path)

    cpu = Stages(Counting("cpu"), FakeDetector(), ProvisionalReading())
    gpu = Stages(Counting("gpu"), FakeDetector(), ProvisionalReading())
    service.process_lot(images, batch, RunPlan(1, 1, 1), cpu, gpu)
    # a órfã não chega à triagem: 3 das 4 fotos, divididas entre os dois dispositivos
    assert seen["cpu"] >= 1 and seen["gpu"] >= 1 and sum(seen.values()) == 3


class FailingGPUDetector(FakeDetector):
    """Falha como a GPU a partir da segunda chamada."""

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()

    def predict(self, path):
        with self.lock:
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("CUDA error: out of memory")
        return super().predict(path)


def test_gpu_failure_falls_back_to_cpu_without_losing_photos(env) -> None:
    photos, _, _ = env
    batch = read_extraction(photos / BASE_NAME)
    images = service.list_images(photos)
    gpu = Stages(FakeTriage(), FailingGPUDetector(), ProvisionalReading())
    rows, records, fell_back = service.process_lot(images, batch, RunPlan(0, 1, 1), None, gpu,
                                                   cpu_fallback=fake_stages)
    expected = service.process_lot(images, batch, RunPlan(1, 0, 1), fake_stages())
    assert fell_back is True and rows == expected[0] and records == expected[1]


def test_other_errors_are_not_hidden_by_the_fallback(env) -> None:
    photos, _, _ = env

    class Broken(FakeDetector):
        def predict(self, path):
            raise RuntimeError("defeito no código")

    batch = read_extraction(photos / BASE_NAME)
    with pytest.raises(RuntimeError, match="defeito"):
        service.process_lot(service.list_images(photos), batch, RunPlan(0, 1, 1), None,
                            Stages(FakeTriage(), Broken(), ProvisionalReading()),
                            cpu_fallback=fake_stages)


# ---------------------------------------------------------------------
# Plano: candidatos, calibração e arquivo de desempenho (P-b)
# ---------------------------------------------------------------------


@pytest.mark.parametrize("logical, gpu, expected", [
    (2, False, [RunPlan(1, 0, 1)]),
    (4, False, [RunPlan(1, 0, 3), RunPlan(3, 0, 1)]),
    (20, False, [RunPlan(1, 0, 19), RunPlan(8, 0, 1), RunPlan(8, 0, 2), RunPlan(6, 0, 3),
                 RunPlan(4, 0, 4)]),
    (4, True, [RunPlan(1, 0, 3), RunPlan(3, 0, 1), RunPlan(0, 1, 3), RunPlan(0, 2, 1)]),
])
def test_candidate_plans_use_every_core_but_one(logical, gpu, expected) -> None:
    plans = service.candidate_plans(logical, gpu)
    assert plans == expected
    assert all(p.cpu_workers * p.threads <= max(1, logical - 1) for p in plans)


def test_hybrid_plans_add_the_gpu_to_the_best_cpu() -> None:
    assert service.hybrid_plans(RunPlan(8, 0, 1)) == [RunPlan(8, 1, 1), RunPlan(8, 2, 1),
                                                      RunPlan(7, 1, 1)]
    assert service.hybrid_plans(RunPlan(1, 0, 3)) == [RunPlan(1, 1, 3), RunPlan(1, 2, 3)]


def _speed(cpu, gpu, plan, images):
    """Medida falsa: cada trabalhador de CPU faz 10 fotos/s, cada um de GPU, 20."""
    return 1000.0 / (10 * plan.cpu_workers + 20 * plan.gpu_workers)


def _engine(tmp_path, monkeypatch, cores, gpu=None, speed=_speed):
    measured = []

    def spy(cpu, gpu_stages, plan, images):
        measured.append(plan)
        return speed(cpu, gpu_stages, plan, images)

    monkeypatch.setattr(service, "measure", spy)
    monkeypatch.setattr(service.machine, "logical_cores", lambda: cores)
    return fake_engine(tmp_path, gpu=gpu), measured


def test_plan_is_measured_once_and_saved(tmp_path, monkeypatch) -> None:
    engine, measured = _engine(tmp_path, monkeypatch, 4)
    first = engine.plan()
    assert first == RunPlan(3, 0, 1) and len(measured) == 2
    saved = json.loads((tmp_path / service.PERFORMANCE_FILE).read_text(encoding="utf-8"))
    assert saved["assinatura"]["nucleos_logicos"] == 4 and len(saved["medidas"]) == 2
    assert engine.plan() == first and len(measured) == 2  # lido do arquivo, sem medir
    assert engine.plan(force=True) == first and len(measured) == 4


def test_hardware_change_triggers_new_calibration(tmp_path, monkeypatch) -> None:
    engine, measured = _engine(tmp_path, monkeypatch, 4)
    engine.plan()
    monkeypatch.setattr(service.machine, "logical_cores", lambda: 8)
    assert engine.plan() == RunPlan(7, 0, 1) and len(measured) == 2 + 4


def test_hybrid_wins_when_the_rates_add_up(tmp_path, monkeypatch) -> None:
    engine, measured = _engine(tmp_path, monkeypatch, 4, gpu="GPU de teste")
    plan = engine.plan()
    assert plan == RunPlan(3, 2, 1) and plan.kind == "hibrido"
    assert RunPlan(0, 2, 1) in measured and RunPlan(3, 1, 1) in measured
    assert engine.plan("cpu") == RunPlan(3, 0, 1)  # forçado, sem medir de novo
    assert engine.plan("gpu").kind == "gpu"


def test_slow_gpu_is_left_out(tmp_path, monkeypatch) -> None:
    def gpu_hurts(cpu, gpu, plan, images):  # a GPU atrapalha: o melhor é só CPU
        return 100.0 / max(1, plan.cpu_workers) + 50.0 * plan.gpu_workers

    engine, _ = _engine(tmp_path, monkeypatch, 4, gpu="GPU lenta", speed=gpu_hurts)
    assert engine.plan() == RunPlan(3, 0, 1)


def test_forcing_gpu_without_gpu_is_refused(tmp_path) -> None:
    with pytest.raises(service.InputError, match="GPU"):
        fake_engine(tmp_path).plan("gpu")


def test_gpu_failing_the_warmup_is_ignored(tmp_path) -> None:
    def load(device):
        if device == "cuda":
            raise RuntimeError("CUDA driver version is insufficient")
        return fake_stages()

    assert fake_engine(tmp_path, gpu="GPU antiga", load=load).usable_gpu() is None


def test_real_measure_runs_on_synthetic_images(tmp_path) -> None:
    images = service.synthetic_images(tmp_path, 2)
    assert service.measure(fake_stages(), fake_stages(), RunPlan(2, 1, 1), images) >= 0
    assert all(p.suffix == ".jpg" for p in images)


def test_plan_descriptions() -> None:
    assert service.describe_plan(RunPlan(7, 2, 1)) == (
        "CPU e GPU: 7 na CPU + 2 na GPU ao mesmo tempo, 1 thread(s) por foto")
    assert service.describe_workers(RunPlan(0, 2, 4)) == "2 na GPU"


def test_config_dir_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(service.CONFIG_DIR_VAR, str(tmp_path))
    assert service.config_dir() == tmp_path


def test_only_the_reader_goes_to_the_gpu(monkeypatch, tmp_path) -> None:
    # G-a (T8.7d): com o detector na GPU, as caixas mudavam e 6,9% das decisões também
    seen = {}

    def fake(name):
        def load(path, sha, device="cpu"):
            seen[name] = device
            return object()
        return load

    monkeypatch.setattr("meter_reader.triage.load_triage", fake("triagem"))
    monkeypatch.setattr("meter_reader.detector.load_detector", fake("detector"))
    monkeypatch.setattr("meter_reader.reader_model.load_reader", fake("leitor"))
    service.load_product_stages("cuda", tmp_path, tmp_path, tmp_path)
    assert seen == {"triagem": "cpu", "detector": "cpu", "leitor": "cuda"}
