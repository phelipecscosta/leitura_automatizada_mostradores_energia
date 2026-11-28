"""Serviço do motor: análise de um lote, em paralelo, na CPU ou na GPU (ET8, T8.4a).

É a camada que a janela e o comando chamam (D1′). Reúne:

- os estágios (triagem, detector e leitor) carregados uma vez por dispositivo;
- o plano de execução: quantas fotos são processadas ao mesmo tempo na CPU e na GPU, e
  as threads por foto. Modelos pequenos, uma foto por vez, rendem pouco com muitas
  threads; o processador inteiro é usado com várias fotos ao mesmo tempo (P-b). No
  perfil híbrido, a CPU e a GPU processam fotos diferentes ao mesmo tempo, tirando da
  mesma fila: as vazões se somam. Os modelos são compartilhados entre as fotos: nenhum
  altera estado na inferência;
- a calibração: na primeira análise numa máquina, mede combinações de CPU, de GPU e
  híbridas sobre imagens sintéticas e grava a mais rápida num arquivo local
  (desempenho.json). Refaz sozinha se o processador, a GPU ou a versão do software
  mudar (E06);
- o retorno à CPU: se a GPU falhar no meio do lote, a foto é refeita na CPU e o
  trabalhador da GPU continua na CPU até o fim, sem perder nada;
- o processamento do lote (spec 2.5): planilha -> detecções e cópia do BaseExtracao ->
  movimentação (E71). Cancelar antes do fim não grava nem move nada.
"""

from __future__ import annotations

import importlib.metadata
import itertools
import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from meter_reader import folders, history, machine
from meter_reader.config import inside_data_dir
from meter_reader.contracts import ControlRow
from meter_reader.control_sheet import (PARAMETERS_DISABLED, PROFILE_CPU, PROFILE_GPU,
                                        PROFILE_GPU_FALLBACK, PROFILE_HYBRID, ExecutionRecord,
                                        RunKind, control_file_name, save_control)
from meter_reader.detections import (PhotoRecord, detections_file_name, fingerprint,
                                     save_detections)
from meter_reader.extraction import read_extraction
from meter_reader.feedback import Summary, format_feedback
from meter_reader.pairing import index_by_photo
from meter_reader.parameters import ParametersTable
from meter_reader.pipeline import DetectorStage, ReaderStage, TriageStage, process_image

# Extensões tratadas como imagens; os demais arquivos da pasta (inclusive o
# próprio BaseExtracao) são ignorados e nunca movidos
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})

# Texto da spec (2.4, ação 3.5)
ALREADY_PROCESSED_MESSAGE = (
    "Este lote já foi processado anteriormente. Deseja processar as imagens presentes "
    "nesta pasta? Os resultados dessas imagens substituirão os anteriores, e os demais "
    "resultados serão mantidos."
)

CPU, CUDA = "cpu", "cuda"
MAX_WORKERS = 8          # teto de fotos simultâneas: memória das máquinas de 8 GB (E04)
CALIBRATION_IMAGES = 32  # mínimo de imagens medidas por combinação
CALIBRATION_PER_WORKER = 4  # e ao menos 4 por foto simultânea, para diluir a última rodada
CONFIG_DIR_VAR = "METER_READER_CONFIG_DIR"
PERFORMANCE_FILE = "desempenho.json"
PERFORMANCE_FORMAT = 2

Progress = Callable[[int, str], None]


class InputError(ValueError):
    """Pasta de origem ou pedido inválido. A mensagem é exibível ao utilizador."""


class AlreadyProcessedError(Exception):
    """O lote já tem planilha de controle, e o complementar não foi pedido."""


class RunCancelled(Exception):
    """O utilizador cancelou; nada foi gravado nem movido."""


class Stages(NamedTuple):
    """Os três estágios do pipeline num mesmo dispositivo."""

    triage: TriageStage
    detector: DetectorStage
    reader: ReaderStage


@dataclass(frozen=True)
class RunPlan:
    """Como processar: fotos ao mesmo tempo na CPU e na GPU, e threads do PyTorch por
    foto. Só CPU: gpu_workers = 0; só GPU: cpu_workers = 0; híbrido: os dois."""

    cpu_workers: int
    gpu_workers: int
    threads: int

    @property
    def uses_gpu(self) -> bool:
        return self.gpu_workers > 0

    @property
    def kind(self) -> str:
        if not self.uses_gpu:
            return "cpu"
        return "gpu" if self.cpu_workers == 0 else "hibrido"


@dataclass(frozen=True)
class RunResult:
    """Resultado de um processamento."""

    rows: list[ControlRow]
    control_path: Path
    kind: RunKind
    feedback: str
    summary: Summary
    profile: str
    ms_per_image: float


def _no_progress(done: int, message: str = "") -> None:
    pass


def _never() -> bool:
    return False


# ---------------------------------------------------------------------
# Plano: candidatos, calibração e arquivo de desempenho
# ---------------------------------------------------------------------


def thread_budget(logical: int) -> int:
    """Threads disponíveis: todos os núcleos lógicos menos 1, que fica para a janela."""
    return max(1, logical - 1)


def candidate_plans(logical: int, gpu: bool) -> list[RunPlan]:
    """Primeira rodada da calibração. Na CPU: 1 foto com todas as threads e várias fotos
    com 1 a 4 threads cada. Na GPU: 1, 2 ou 4 fotos ao mesmo tempo (a CPU prepara as
    fotos; as redes rodam na GPU). As híbridas dependem da melhor CPU (hybrid_plans)."""
    budget = thread_budget(logical)
    plans = [RunPlan(1, 0, budget)]
    for threads in (1, 2, 3, 4):
        workers = min(MAX_WORKERS, budget // threads)
        if workers >= 2:
            plans.append(RunPlan(workers, 0, threads))
    if gpu:
        for workers in (1, 2, 4):
            if workers <= budget:
                plans.append(RunPlan(0, workers, max(1, min(4, budget // workers))))
    return list(dict.fromkeys(plans))  # sem repetidos, na ordem


def hybrid_plans(best_cpu: RunPlan) -> list[RunPlan]:
    """Segunda rodada: a melhor combinação de CPU somada a 1 ou 2 fotos na GPU, e a
    mesma com uma foto a menos na CPU, para sobrar processador para alimentar a GPU."""
    w, t = best_cpu.cpu_workers, best_cpu.threads
    plans = [RunPlan(w, 1, t), RunPlan(w, 2, t)]
    if w > 1:
        plans.append(RunPlan(w - 1, 1, t))
    return plans


def config_dir() -> Path:
    """Pasta de configuração local do software, gravável sem administrador.

    No Windows, %LOCALAPPDATA%\\Leitura de Medidores (o padrão do sistema para as
    configurações de um programa por utilizador). A variável METER_READER_CONFIG_DIR a
    substitui (testes). Não guarda dados do cliente.
    """
    override = os.getenv(CONFIG_DIR_VAR)
    if override:
        return Path(override)
    base = os.getenv("LOCALAPPDATA")
    if sys.platform == "win32" and base:
        return Path(base) / "Leitura de Medidores"
    return Path.home() / ".local" / "share" / "leitura-de-medidores"


def hardware_signature(gpu: str | None) -> dict:
    """O que, se mudar, exige calibrar de novo."""
    try:
        version = importlib.metadata.version("meter-reader")
    except importlib.metadata.PackageNotFoundError:
        version = "desconhecida"
    return {"processador": machine.cpu_name(), "nucleos_logicos": machine.logical_cores(),
            "gpu": gpu, "torch": torch.__version__, "software": version}


def synthetic_images(folder: Path, count: int = 8) -> list[Path]:
    """Imagens sintéticas (480 × 360, com faixas e ruído) para medir as combinações.
    Nenhuma foto do cliente é usada na calibração."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(count):
        base = np.tile(np.linspace(0, 255, 480, dtype=np.float32), (360, 1))
        noise = rng.normal(0, 40, (360, 480))
        gray = np.clip(base * (0.5 + 0.1 * i) + noise, 0, 255).astype(np.uint8)
        path = folder / f"sintetica_{i}.jpg"
        Image.fromarray(np.stack([gray] * 3, axis=-1)).save(path, quality=90)
        paths.append(path)
    return paths


def exercise(stages: Stages, path: Path) -> None:
    """Trabalho de uma foto na calibração: as três redes, sem decisão. O leitor lê dois
    recortes fixos (display e número de série), como numa foto típica."""
    stages.triage.predict(path)
    stages.detector.predict(path)
    model = getattr(stages.reader, "model", None)
    if model is not None:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        model.read([image.crop((120, 120, 360, 190))], "display_digital")
        model.read([image.crop((150, 230, 330, 260))], "numero_serie")


def measure(cpu: Stages | None, gpu: Stages | None, plan: RunPlan,
            images: list[Path]) -> float:
    """Milissegundos por foto de um plano, depois de um aquecimento por trabalhador."""
    total = plan.cpu_workers + plan.gpu_workers
    count = max(CALIBRATION_IMAGES, CALIBRATION_PER_WORKER * total)
    work = [images[i % len(images)] for i in range(count)]
    run_parallel(total, plan, cpu, gpu, lambda stages, i: exercise(stages, work[i]))
    start = time.perf_counter()
    run_parallel(count, plan, cpu, gpu, lambda stages, i: exercise(stages, work[i]))
    return 1000 * (time.perf_counter() - start) / count


def run_parallel(count: int, plan: RunPlan, cpu: Stages | None, gpu: Stages | None,
                 work: Callable[[Stages, int], object], cancelled: Callable[[], bool] = _never,
                 on_result: Callable[[int], None] | None = None,
                 cpu_fallback: Callable[[], Stages] | None = None) -> tuple[list, bool]:
    """Executa work(estágios, i) para i de 0 a count - 1, com os trabalhadores do plano
    tirando índices de uma mesma fila. Devolve os resultados na ordem e se houve retorno
    à CPU. Um erro que não seja falha da GPU interrompe tudo e sobe."""
    torch.set_num_threads(plan.threads)
    indexes = itertools.count()
    lock = threading.Lock()
    results: list = [None] * count
    state: dict = {"error": None, "fell_back": False}

    def fallback_stages() -> Stages:
        if cpu is not None:
            return cpu
        if cpu_fallback is None:
            raise RuntimeError("Sem estágios de CPU para o retorno.")
        with lock:
            state.setdefault("cpu", cpu_fallback())
        return state["cpu"]

    def loop(stages: Stages, on_gpu: bool) -> None:
        while state["error"] is None and not cancelled():
            with lock:
                i = next(indexes)
            if i >= count:
                return
            try:
                results[i] = work(stages, i)
            except Exception as exc:  # noqa: BLE001 — só a falha da GPU é tratada aqui
                if not (on_gpu and _is_gpu_failure(exc)):
                    state["error"] = exc
                    return
                state["fell_back"], on_gpu = True, False
                try:
                    stages = fallback_stages()
                    results[i] = work(stages, i)
                except Exception as again:  # noqa: BLE001
                    state["error"] = again
                    return
            if on_result is not None:
                with lock:
                    on_result(i)

    threads = ([threading.Thread(target=loop, args=(cpu, False), daemon=True)
                for _ in range(plan.cpu_workers)]
               + [threading.Thread(target=loop, args=(gpu, True), daemon=True)
                  for _ in range(plan.gpu_workers)])
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if state["error"] is not None:
        raise state["error"]
    return results, state["fell_back"]


def _read_performance(path: Path, signature: dict) -> list[dict] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("formato") != PERFORMANCE_FORMAT or data.get("assinatura") != signature:
        return None
    return data.get("medidas")


def _write_performance(path: Path, signature: dict, measures: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"formato": PERFORMANCE_FORMAT, "assinatura": signature,
               "data": datetime.now().isoformat(timespec="seconds"), "medidas": measures}
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix="~tmp_", suffix=".json")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _best(measures: list[dict], kind: str | None) -> RunPlan | None:
    """Plano mais rápido; com `kind` ("cpu" ou "gpu"), só entre os daquele tipo."""
    plans = [(RunPlan(m["cpu_workers"], m["gpu_workers"], m["threads"]), m["ms_por_foto"])
             for m in measures]
    usable = [(p, ms) for p, ms in plans if kind is None or p.kind == kind]
    return min(usable, key=lambda pm: pm[1])[0] if usable else None


# ---------------------------------------------------------------------
# Motor: estágios por dispositivo, plano e análise
# ---------------------------------------------------------------------


class Engine:
    """Carrega os estágios uma vez por dispositivo e decide o plano de execução.

    `load(device)` devolve os Stages naquele dispositivo; erros de artefato sobem como
    estão. `versions` vai para a aba Execução.
    """

    def __init__(self, load: Callable[[str], Stages], versions: str,
                 gpu: Callable[[], str | None] = machine.gpu_name,
                 directory: Callable[[], Path] = config_dir) -> None:
        self._load = load
        self.versions = versions
        self._gpu_probe = gpu
        self._directory = directory
        self._stages: dict[str, Stages] = {}
        self._lock = threading.Lock()
        self._gpu_checked = False
        self._gpu: str | None = None

    def stages(self, device: str) -> Stages:
        """Estágios no dispositivo, carregados na primeira vez."""
        with self._lock:
            if device not in self._stages:
                self._stages[device] = self._load(device)
            return self._stages[device]

    def usable_gpu(self) -> str | None:
        """Nome da GPU, se ela existe e passa no aquecimento; senão, None (E06)."""
        if not self._gpu_checked:
            self._gpu_checked = True
            name = self._gpu_probe()
            if name is not None:
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        exercise(self.stages(CUDA), synthetic_images(Path(tmp), 1)[0])
                    self._gpu = name
                except Exception:  # noqa: BLE001 — qualquer falha da GPU leva à CPU
                    self._stages.pop(CUDA, None)
        return self._gpu

    def plan(self, profile: str = "auto", force: bool = False,
             progress: Progress = _no_progress) -> RunPlan:
        """Plano gravado para esta máquina, ou calibração (P-b). `profile`: "auto" (o mais
        rápido, que pode ser híbrido), "cpu" ou "gpu" (forçados; ensaio de paridade)."""
        if profile not in ("auto", "cpu", "gpu"):
            raise InputError("Perfil desconhecido: use auto, cpu ou gpu.")
        gpu = self.usable_gpu()
        if profile == "gpu" and gpu is None:
            raise InputError("Não há GPU utilizável nesta máquina.")
        signature = hardware_signature(gpu)
        path = self._directory() / PERFORMANCE_FILE
        measures = None if force else _read_performance(path, signature)
        if measures is None:
            measures = self.calibrate(gpu is not None, progress)
            _write_performance(path, signature, measures)
        return _best(measures, None if profile == "auto" else profile)

    def calibrate(self, with_gpu: bool, progress: Progress = _no_progress) -> list[dict]:
        """Mede as combinações em duas rodadas (só CPU e só GPU; depois as híbridas sobre
        a melhor CPU) e devolve as medidas (ms por foto)."""
        first = candidate_plans(machine.logical_cores(), with_gpu)
        total = len(first) + (3 if with_gpu else 0)
        measures: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            images = synthetic_images(Path(tmp))

            def run(plans: list[RunPlan]) -> None:
                for plan in plans:
                    progress(len(measures), "Ajustando o desempenho a este computador (só na "
                                            f"primeira vez): medida {len(measures) + 1} de "
                                            f"{total}")
                    ms = measure(self.stages(CPU) if plan.cpu_workers else None,
                                 self.stages(CUDA) if plan.gpu_workers else None, plan, images)
                    measures.append({"cpu_workers": plan.cpu_workers,
                                     "gpu_workers": plan.gpu_workers,
                                     "threads": plan.threads, "ms_por_foto": round(ms, 2)})

            run(first)
            if with_gpu:
                run([p for p in hybrid_plans(_best(measures, "cpu"))
                     if p not in {_plan_of(m) for m in measures}])
        progress(len(measures), "Ajuste concluído.")
        return measures


def _plan_of(measure_entry: dict) -> RunPlan:
    return RunPlan(measure_entry["cpu_workers"], measure_entry["gpu_workers"],
                   measure_entry["threads"])


def _is_gpu_failure(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "CUDA" in str(exc).upper()


def process_lot(images: list[Path], batch, plan: RunPlan, cpu: Stages | None,
                gpu: Stages | None = None, parameters: ParametersTable | None = None,
                progress: Progress = _no_progress, cancelled: Callable[[], bool] = _never,
                cpu_fallback: Callable[[], Stages] | None = None,
                ) -> tuple[list[ControlRow], list[PhotoRecord], bool]:
    """Decide as linhas e os registros de todas as fotos, na ordem recebida, com os
    trabalhadores do plano. Devolve também se houve retorno à CPU.

    Cancelamento: as fotos ainda não iniciadas são puladas e RunCancelled sobe; nada é
    gravado. Falha da GPU: a foto é refeita na CPU e o trabalhador segue na CPU.
    """
    index = index_by_photo(batch)
    done = itertools.count(1)

    def work(stages: Stages, i: int):
        records: list[PhotoRecord] = []
        row = process_image(images[i], index, *stages, records, parameters)
        if not records:
            return row, None
        # Impressão digital da foto como ela foi lida (H-b)
        return row, replace(records[0], sha256=fingerprint(images[i]))

    def finished(i: int) -> None:
        n = next(done)
        progress(n, f"Foto {n:,} de {len(images):,}".replace(",", "."))

    results, fell_back = run_parallel(len(images), plan, cpu, gpu, work, cancelled, finished,
                                      cpu_fallback)
    if cancelled():
        raise RunCancelled("Processamento cancelado. Nada foi gravado nem movido.")
    rows = [r[0] for r in results]
    records = [r[1] for r in results if r[1] is not None]
    return rows, records, fell_back


def list_images(folder: Path) -> list[Path]:
    """Imagens da pasta (sem subpastas), em ordem de nome."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def check_source(source: Path, output_root: Path) -> None:
    """Recusa pastas de origem que o processamento não pode esvaziar."""
    if not source.is_dir():
        raise InputError("A pasta das fotos não existe.")
    if source == output_root or output_root in source.parents:
        raise InputError("A pasta das fotos não pode ficar dentro da pasta de saída.")
    if inside_data_dir(source):
        # E15: a base original é somente leitura; o processamento usa uma cópia
        raise InputError("A pasta das fotos está na base original, que é somente leitura. "
                         "Processe uma cópia.")


def lot_status(base_path: Path | str, output_root: Path) -> tuple[object, Path, bool]:
    """Lê o BaseExtracao (falha cedo) e diz se o lote já foi processado (spec 2.5.2.1)."""
    batch = read_extraction(base_path)
    lot = folders.lot_dir(output_root, batch.batch_date)
    control_path = lot / control_file_name(batch.batch_date)
    return batch, control_path, control_path.exists()


def analyze(photos_dir: Path | str, base_path: Path | str, *, complementary: bool,
            output_root: Path, engine: Engine, plan: RunPlan,
            parameters: ParametersTable | None = None, progress: Progress = _no_progress,
            cancelled: Callable[[], bool] = _never,
            now: Callable[[], datetime] = datetime.now) -> RunResult:
    """Executa um processamento completo ou complementar."""
    batch, control_path, exists = lot_status(base_path, output_root)
    lot = control_path.parent
    source = Path(photos_dir).expanduser().resolve()
    check_source(source, output_root)
    if exists and not complementary:
        raise AlreadyProcessedError(ALREADY_PROCESSED_MESSAGE)
    if complementary and not exists:
        raise InputError("Não há processamento anterior deste lote para complementar.")
    images = list_images(source)
    if not images:
        raise InputError("A pasta indicada não contém imagens.")

    progress(0, "Carregando os modelos…")
    cpu = engine.stages(CPU) if plan.cpu_workers else None
    gpu = engine.stages(CUDA) if plan.uses_gpu else None
    reader_version = (cpu or gpu).reader.version
    start = time.perf_counter()  # mede só o processamento das imagens (E115)
    rows, records, fell_back = process_lot(images, batch, plan, cpu, gpu, parameters, progress,
                                           cancelled, lambda: engine.stages(CPU))
    ms_per_image = 1000 * (time.perf_counter() - start) / len(images)

    kind = RunKind.COMPLEMENTARY if exists else RunKind.FULL
    profile = (PROFILE_GPU_FALLBACK if fell_back else
               {"cpu": PROFILE_CPU, "gpu": PROFILE_GPU, "hibrido": PROFILE_HYBRID}[plan.kind])
    state = PARAMETERS_DISABLED if parameters is None else parameters.state
    record = ExecutionRecord(
        now(), kind, profile, f"{engine.versions}; leitura {reader_version}", state,
        len(images), ms_per_image,
        machine.describe_machine(engine.usable_gpu() if plan.uses_gpu else None),
        plan.threads, describe_workers(plan))
    lot.mkdir(parents=True, exist_ok=True)
    progress(len(images), "Gravando a planilha e movendo as fotos…")
    save_control(control_path, rows, record)  # primeiro grava a planilha (E71)
    try:
        # Depois, o apoio do painel de revisão (G-a′, A-a) e só então a movimentação
        system = folders.system_dir(lot)
        save_detections(system / detections_file_name(batch.batch_date), records,
                        [p.name for p in images])
        folders.copy_extraction(base_path, lot)
        try:  # a aba Execução já registra o processamento; o histórico não o bloqueia
            history.append(history.history_path(lot, batch.batch_date), [history.event_line(
                history.PROCESSING, f"{kind.value}: {len(images)} imagens; perfil {profile}")])
        except history.HistoryLockedError:
            pass
        folders.move_images(source, rows, lot)
    except OSError as exc:
        raise InputError("A planilha foi gravada, mas a movimentação das imagens parou no "
                         "meio. As imagens que ficaram na pasta de origem podem ser "
                         "processadas de novo pelo processamento complementar.") from exc

    stale = folders.stale_copies(rows, lot)
    stale_file = folders.write_stale_list(lot, stale, batch.batch_date)
    summary = Summary.from_rows(rows)
    feedback = format_feedback(
        summary, control_path, updated=exists, parameters=state,
        stale_by_folder=folders.stale_by_folder(stale, lot),
        stale_list=None if stale_file is None else stale_file.name)
    return RunResult(rows, control_path, kind, feedback, summary, profile, ms_per_image)


def describe_workers(plan: RunPlan) -> str:
    """Coluna "Fotos simultâneas" da aba Execução."""
    parts = []
    if plan.cpu_workers:
        parts.append(f"{plan.cpu_workers} na CPU")
    if plan.gpu_workers:
        parts.append(f"{plan.gpu_workers} na GPU")
    return " + ".join(parts)


def describe_plan(plan: RunPlan) -> str:
    """Texto curto do plano, para o comando e a janela."""
    label = {"cpu": "CPU", "gpu": "GPU", "hibrido": "CPU e GPU"}[plan.kind]
    return (f"{label}: {describe_workers(plan)} ao mesmo tempo, "
            f"{plan.threads} thread(s) por foto")


# Triagem e detector: sempre na CPU, em qualquer perfil (G-a, T8.7d)
CPU_ONLY_DEVICE = "cpu"


def load_product_stages(device: str, triage_path: Path, detector_path: Path,
                        reader_path: Path) -> Stages:
    """Estágios do produto, conferidos pelo SHA-256. Só o leitor vai para o dispositivo
    indicado: a triagem e o detector rodam sempre na CPU (G-a, T8.7d). Com o detector na
    GPU, 25% das caixas se deslocavam e 6,9% das decisões do 22/05 mudavam; com a mesma
    caixa, o leitor na GPU decide igual à CPU (E111)."""
    from meter_reader.detector import PRODUCT_DETECTOR_SHA256, load_detector
    from meter_reader.reader_model import PRODUCT_READER_SHA256, load_reader
    from meter_reader.reading import ArtifactReader
    from meter_reader.triage import PRODUCT_TRIAGE_SHA256, load_triage

    return Stages(load_triage(triage_path, PRODUCT_TRIAGE_SHA256, CPU_ONLY_DEVICE),
                  load_detector(detector_path, PRODUCT_DETECTOR_SHA256, CPU_ONLY_DEVICE),
                  ArtifactReader(load_reader(reader_path, PRODUCT_READER_SHA256, device),
                                 f"L2-12 {PRODUCT_READER_SHA256[:12]}"))


def product_versions() -> str:
    """Versões da triagem e do detector para a aba Execução (a do leitor vem do estágio)."""
    from meter_reader.detector import PRODUCT_DETECTOR_SHA256
    from meter_reader.triage import PRODUCT_TRIAGE_SHA256
    return (f"triagem C4 {PRODUCT_TRIAGE_SHA256[:12]}; "
            f"detector S1_coco {PRODUCT_DETECTOR_SHA256[:12]}")
