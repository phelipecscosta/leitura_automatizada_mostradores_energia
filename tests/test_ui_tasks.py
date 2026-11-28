"""Testes da tarefa em segundo plano da interface (T8.1)."""

from __future__ import annotations

import threading
from functools import partial

from meter_reader.ui.tasks import UNEXPECTED_ERROR, BackgroundTask, proof_job


def test_job_reports_progress_until_the_end() -> None:
    task = BackgroundTask()
    assert task.start(partial(proof_job, steps=5, delay=0), total=5)
    task.wait(5)
    state = task.snapshot()
    assert state["running"] is False
    assert (state["done"], state["total"]) == (5, 5)
    assert state["cancelled"] is False and state["error"] is None


def test_cancel_stops_at_the_next_safe_point() -> None:
    task = BackgroundTask()
    started = threading.Event()

    def job(progress, cancelled):
        started.set()
        while not cancelled():
            pass
        progress(1, "parou")

    task.start(job, total=10)
    started.wait(5)
    task.cancel()
    task.wait(5)
    state = task.snapshot()
    assert state["cancelled"] is True and state["running"] is False


def test_second_task_is_refused_while_one_is_running() -> None:
    task = BackgroundTask()
    release = threading.Event()
    task.start(lambda progress, cancelled: release.wait(5), total=1)
    assert task.start(partial(proof_job, steps=1, delay=0), total=1) is False
    release.set()
    task.wait(5)
    assert task.start(partial(proof_job, steps=1, delay=0), total=1) is True
    task.wait(5)


def test_error_message_never_shows_the_exception_text() -> None:
    task = BackgroundTask()

    def job(progress, cancelled):
        raise ValueError(r"C:\cliente\foto_123.jpg")

    task.start(job, total=1)
    task.wait(5)
    state = task.snapshot()
    assert state["error"] == UNEXPECTED_ERROR
    assert "foto" not in state["error"]


def test_user_errors_show_their_message_and_results_are_kept() -> None:
    task = BackgroundTask()

    class Readable(ValueError):
        pass

    def failing(progress, cancelled):
        raise Readable("A pasta das fotos não existe.")

    task.start(failing, user_errors=(Readable,))
    task.wait(5)
    assert task.snapshot()["error"] == "A pasta das fotos não existe."

    def ok(progress, cancelled):
        progress(3, "feito", total=3)
        return {"aprovadas": 2}

    task.start(ok)
    task.wait(5)
    state = task.snapshot()
    assert state["result"] == {"aprovadas": 2} and (state["done"], state["total"]) == (3, 3)
