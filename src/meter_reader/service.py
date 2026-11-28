"""Serviço do motor: análise de um lote, em paralelo, na CPU ou na GPU (ET8, T8.4a).

É a camada que a janela e o comando chamam (D1′). Reúne:

- os estágios (triagem, detector e leitor) carregados uma vez por dispositivo;
- o plano de execução: dispositivo, fotos simultâneas e threads por foto. Modelos
  pequenos, uma foto por vez, rendem pouco com muitas threads; o processador inteiro é
  usado processando várias fotos ao mesmo tempo (P-b). Os modelos são compartilhados
  entre as fotos: nenhum altera estado na inferência;
- a calibração: na primeira análise numa máquina, mede algumas combinações sobre
  imagens sintéticas e grava a mais rápida num arquivo local (desempenho.json). Refaz
  sozinha se o processador, a GPU ou a versão do software mudar. A GPU só é usada se
  ganhar da CPU (E06);
- o retorno à CPU: se a GPU falhar no meio do lote, a foto é refeita na CPU e o
  restante segue na CPU, sem perder nada;
- o processamento do lote (spec 2.5): planilha -> detecções e cópia do BaseExtracao ->
  movimentação (E71). Cancelar antes do fim não grava nem move nada.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from meter_reader import folders, machine
from meter_reader.config import inside_data_dir
from meter_reader.contracts import ControlRow
from meter_reader.control_sheet import (PARAMETERS_DISABLED, PROFILE_CPU, PROFILE_GPU,
                                        PROFILE_GPU_FALLBACK, ExecutionRecord, RunKind,
                                        control_file_name, save_control)
from meter_reader.detections import PhotoRecord, detections_file_name, save_detections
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
CALIBRATION_IMAGES = 16  # mínimo de imagens medidas por combinação
CONFIG_DIR_VAR = "METER_READER_CONFIG_DIR"
PERFORMANCE_FILE = "desempenho.json"
PERFORMANCE_FORMAT = 1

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
    """Como processar: dispositivo, fotos simultâneas e threads do PyTorch por foto."""

    device: str
    workers: int
    threads: int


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
    """Combinações medidas na calibração. Na CPU: 1 foto com todas as threads e várias
    fotos com 1 a 4 threads cada. Na GPU: 1, 2 ou 4 fotos preparadas ao mesmo tempo na
    CPU (abrir o arquivo e o realce), com as redes na GPU."""
    budget = thread_budget(logical)
    plans = [RunPlan(CPU, 1, budget)]
    for threads in (1, 2, 3, 4):
        workers = min(MAX_WORKERS, budget // threads)
        if workers >= 2:
            plans.append(RunPlan(CPU, workers, threads))
    if gpu:
        for workers in (1, 2, 4):
            if workers <= budget:
                plans.append(RunPlan(CUDA, workers, max(1, min(4, budget // workers))))
    return list(dict.fromkeys(plans))  # sem repetidos, na ordem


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


def measure(stages: Stages, plan: RunPlan, images: list[Path]) -> float:
    """Milissegundos por foto de um plano, depois de um aquecimento por trabalhador."""
    torch.set_num_threads(plan.threads)
    count = max(CALIBRATION_IMAGES, 2 * plan.workers)
    work = [images[i % len(images)] for i in range(count)]
    with ThreadPoolExecutor(plan.workers) as pool:
        list(pool.map(lambda p: exercise(stages, p), work[:plan.workers]))
        start = time.perf_counter()
        list(pool.map(lambda p: exercise(stages, p), work))
        elapsed = time.perf_counter() - start
    return 1000 * elapsed / count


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


def _best(measures: list[dict], device: str | None) -> RunPlan | None:
    usable = [m for m in measures if device is None or m["device"] == device]
    if not usable:
        return None
    best = min(usable, key=lambda m: m["ms_por_foto"])
    return RunPlan(best["device"], best["workers"], best["threads"])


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
        rápido), "cpu" ou "gpu" (forçados; usados no ensaio de paridade)."""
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
        device = {"auto": None, "cpu": CPU, "gpu": CUDA}[profile]
        return _best(measures, device)

    def calibrate(self, with_gpu: bool, progress: Progress = _no_progress) -> list[dict]:
        """Mede cada combinação candidata; devolve as medidas (ms por foto)."""
        plans = candidate_plans(machine.logical_cores(), with_gpu)
        measures = []
        with tempfile.TemporaryDirectory() as tmp:
            images = synthetic_images(Path(tmp))
            for i, plan in enumerate(plans, start=1):
                progress(i - 1, f"Ajustando o desempenho a este computador (só na primeira "
                                f"vez): combinação {i} de {len(plans)}")
                ms = measure(self.stages(plan.device), plan, images)
                measures.append({**asdict(plan), "ms_por_foto": round(ms, 2)})
        progress(len(plans), "Ajuste concluído.")
        return measures


def _is_gpu_failure(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "CUDA" in str(exc).upper()


def process_lot(images: list[Path], batch, stages: Stages, plan: RunPlan,
                parameters: ParametersTable | None = None, progress: Progress = _no_progress,
                cancelled: Callable[[], bool] = _never,
                cpu_fallback: Callable[[], Stages] | None = None,
                ) -> tuple[list[ControlRow], list[PhotoRecord], bool]:
    """Decide as linhas e os registros de todas as fotos, na ordem recebida, com
    `plan.workers` fotos ao mesmo tempo. Devolve também se houve retorno à CPU.

    Cancelamento: as fotos ainda não iniciadas são puladas e RunCancelled sobe; nada é
    gravado. Falha da GPU: a foto é refeita na CPU e as seguintes também vão para a CPU.
    """
    index = index_by_photo(batch)
    torch.set_num_threads(plan.threads)
    state = {"stages": stages, "fell_back": False}
    lock = threading.Lock()

    def one(path: Path):
        if cancelled():
            return None
        current = state["stages"]
        records: list[PhotoRecord] = []
        try:
            row = process_image(path, index, *current, records, parameters)
        except Exception as exc:  # noqa: BLE001 — só a falha da GPU é tratada aqui
            if cpu_fallback is None or not _is_gpu_failure(exc):
                raise
            with lock:
                if not state["fell_back"]:
                    state["stages"], state["fell_back"] = cpu_fallback(), True
            records = []
            row = process_image(path, index, *state["stages"], records, parameters)
        return row, (records[0] if records else None)

    results: list = [None] * len(images)
    done = 0
    with ThreadPoolExecutor(max(1, plan.workers)) as pool:
        futures = {pool.submit(one, path): i for i, path in enumerate(images)}
        for future in as_completed(futures):
            outcome = future.result()
            if outcome is None:
                continue
            results[futures[future]] = outcome
            done += 1
            progress(done, f"Foto {done:,} de {len(images):,}".replace(",", "."))
    if cancelled():
        raise RunCancelled("Processamento cancelado. Nada foi gravado nem movido.")
    rows = [r[0] for r in results]
    records = [r[1] for r in results if r[1] is not None]
    return rows, records, state["fell_back"]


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
    stages = engine.stages(plan.device)
    fallback = None
    if plan.device != CPU:
        cpu_plan = _cpu_threads_after_fallback(engine)
        fallback = lambda: _switch_to_cpu(engine, cpu_plan)  # noqa: E731
    start = time.perf_counter()  # mede só o processamento das imagens (E115)
    rows, records, fell_back = process_lot(images, batch, stages, plan, parameters, progress,
                                           cancelled, fallback)
    ms_per_image = 1000 * (time.perf_counter() - start) / len(images)

    kind = RunKind.COMPLEMENTARY if exists else RunKind.FULL
    profile = (PROFILE_CPU if plan.device == CPU
               else PROFILE_GPU_FALLBACK if fell_back else PROFILE_GPU)
    state = PARAMETERS_DISABLED if parameters is None else parameters.state
    record = ExecutionRecord(
        now(), kind, profile, f"{engine.versions}; leitura {stages.reader.version}", state,
        len(images), ms_per_image,
        machine.describe_machine(engine.usable_gpu() if plan.device != CPU else None),
        plan.threads, plan.workers)
    lot.mkdir(parents=True, exist_ok=True)
    progress(len(images), "Gravando a planilha e movendo as fotos…")
    save_control(control_path, rows, record)  # primeiro grava a planilha (E71)
    try:
        # Depois, o apoio do painel de revisão (G-a′, A-a) e só então a movimentação
        system = folders.system_dir(lot)
        save_detections(system / detections_file_name(batch.batch_date), records,
                        [p.name for p in images])
        folders.copy_extraction(base_path, lot)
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


def _cpu_threads_after_fallback(engine: Engine) -> RunPlan | None:
    try:
        return engine.plan("cpu")
    except InputError:
        return None


def _switch_to_cpu(engine: Engine, cpu_plan: RunPlan | None) -> Stages:
    """Retorno à CPU: threads da melhor combinação de CPU medida; as fotos simultâneas
    continuam as do plano da GPU até o fim do lote."""
    if cpu_plan is not None:
        torch.set_num_threads(cpu_plan.threads)
    return engine.stages(CPU)


def describe_plan(plan: RunPlan) -> str:
    """Texto curto do plano, para o comando e a janela."""
    where = "GPU" if plan.device == CUDA else "CPU"
    return f"{where}: {plan.workers} foto(s) ao mesmo tempo, {plan.threads} thread(s) cada"


def load_product_stages(device: str, triage_path: Path, detector_path: Path,
                        reader_path: Path) -> Stages:
    """Estágios do produto, conferidos pelo SHA-256, no dispositivo indicado."""
    from meter_reader.detector import PRODUCT_DETECTOR_SHA256, load_detector
    from meter_reader.reader_model import PRODUCT_READER_SHA256, load_reader
    from meter_reader.reading import ArtifactReader
    from meter_reader.triage import PRODUCT_TRIAGE_SHA256, load_triage

    return Stages(load_triage(triage_path, PRODUCT_TRIAGE_SHA256, device),
                  load_detector(detector_path, PRODUCT_DETECTOR_SHA256, device),
                  ArtifactReader(load_reader(reader_path, PRODUCT_READER_SHA256, device),
                                 f"L2-12 {PRODUCT_READER_SHA256[:12]}"))


def product_versions() -> str:
    """Versões da triagem e do detector para a aba Execução (a do leitor vem do estágio)."""
    from meter_reader.detector import PRODUCT_DETECTOR_SHA256
    from meter_reader.triage import PRODUCT_TRIAGE_SHA256
    return (f"triagem C4 {PRODUCT_TRIAGE_SHA256[:12]}; "
            f"detector S1_coco {PRODUCT_DETECTOR_SHA256[:12]}")
