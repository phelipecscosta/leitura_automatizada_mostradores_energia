"""Tarefa em segundo plano da interface (E115; ET8, T8.1 e T8.4b).

Uma tarefa por vez, numa thread própria, para que a janela não trave durante um
processamento longo. A interface não recebe chamadas da thread: ela consulta o
estado (`snapshot`) em intervalos curtos. O cancelamento é cooperativo: a tarefa
consulta `cancelled()` entre os passos e para no próximo ponto seguro.

Erros: as exceções listadas em `user_errors` têm mensagens escritas para o
utilizador, sem valores do cliente, e são exibidas como estão. Qualquer outra vira
uma mensagem genérica, porque o texto pode conter caminhos ou valores do cliente.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

# Assinaturas que a tarefa recebe: progress(feitos, mensagem, total) e cancelled() -> bool
Progress = Callable[..., None]
Cancelled = Callable[[], bool]
Job = Callable[[Progress, Cancelled], object]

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
    result: object = None  # o que a tarefa devolveu (já pronto para JSON)


class BackgroundTask:
    """Executa uma tarefa por vez numa thread e expõe o progresso."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = TaskState()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, job: Job, total: int = 0,
              user_errors: tuple[type[BaseException], ...] = ()) -> bool:
        """Inicia a tarefa; devolve False se outra ainda estiver rodando."""
        with self._lock:
            if self._state.running:
                return False
            self._state = TaskState(running=True, total=total)
            self._cancel.clear()
        self._thread = threading.Thread(target=self._run, args=(job, user_errors), daemon=True)
        self._thread.start()
        return True

    def _run(self, job: Job, user_errors) -> None:
        error, result = None, None
        try:
            result = job(self._progress, self._cancel.is_set)
        except user_errors as exc:
            error = str(exc)
        except Exception:  # noqa: BLE001 — a interface precisa saber que parou
            error = UNEXPECTED_ERROR
        with self._lock:
            self._state.running = False
            self._state.cancelled = self._cancel.is_set()
            self._state.error = error
            self._state.result = result

    def _progress(self, done: int, message: str = "", total: int | None = None) -> None:
        with self._lock:
            self._state.done = done
            self._state.message = message
            if total is not None:
                self._state.total = total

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
    """Tarefa de prova da T8.1 (usada nos testes da fila)."""
    for i in range(steps):
        if cancelled():
            return
        time.sleep(delay)
        progress(i + 1, f"Passo {i + 1} de {steps}")
