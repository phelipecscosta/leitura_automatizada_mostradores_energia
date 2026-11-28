"""Tarefa em segundo plano da interface (E115; ET8, T8.1).

Uma tarefa por vez, numa thread própria, para que a janela não trave durante um
processamento longo. A interface não recebe chamadas da thread: ela consulta o
estado (`snapshot`) em intervalos curtos. O cancelamento é cooperativo: a tarefa
consulta `cancelled()` entre os passos e para no próximo ponto seguro.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

# Assinaturas que a tarefa recebe: progress(feitos, mensagem) e cancelled() -> bool
Progress = Callable[[int, str], None]
Cancelled = Callable[[], bool]
Job = Callable[[Progress, Cancelled], None]

# Mensagem exibida quando a tarefa falha por um erro não previsto. O texto da
# exceção não é mostrado, porque pode conter caminhos ou valores do cliente.
UNEXPECTED_ERROR = "A tarefa parou por um erro inesperado."


@dataclass
class TaskState:
    """Estado visível pela interface."""

    running: bool = False
    done: int = 0
    total: int = 0
    message: str = ""
    cancelled: bool = False
    error: str | None = None


class BackgroundTask:
    """Executa uma tarefa por vez numa thread e expõe o progresso."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = TaskState()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, job: Job, total: int) -> bool:
        """Inicia a tarefa; devolve False se outra ainda estiver rodando."""
        with self._lock:
            if self._state.running:
                return False
            self._state = TaskState(running=True, total=total)
            self._cancel.clear()
        self._thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        self._thread.start()
        return True

    def _run(self, job: Job) -> None:
        error = None
        try:
            job(self._progress, self._cancel.is_set)
        except Exception:  # noqa: BLE001 — a interface precisa saber que parou
            error = UNEXPECTED_ERROR
        with self._lock:
            self._state.running = False
            self._state.cancelled = self._cancel.is_set()
            self._state.error = error

    def _progress(self, done: int, message: str = "") -> None:
        with self._lock:
            self._state.done = done
            self._state.message = message

    def cancel(self) -> None:
        """Pede o cancelamento; a tarefa para no próximo ponto seguro."""
        self._cancel.set()

    def snapshot(self) -> dict:
        """Cópia do estado, pronta para ir à interface como JSON."""
        with self._lock:
            return asdict(self._state)

    def wait(self, timeout: float | None = None) -> None:
        """Espera a tarefa terminar (usado nos testes)."""
        if self._thread is not None:
            self._thread.join(timeout)


def proof_job(progress: Progress, cancelled: Cancelled, steps: int = 50,
              delay: float = 0.05) -> None:
    """Tarefa de prova da T8.1: só avança o progresso. Sai na T8.4."""
    for i in range(steps):
        if cancelled():
            return
        time.sleep(delay)
        progress(i + 1, f"Passo {i + 1} de {steps}")
