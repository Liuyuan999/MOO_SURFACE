"""Lightweight progress heartbeats for long, restartable experiments."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import resource
import threading
import time
from typing import Iterator


class ProgressReporter:
    """Emit immediately flushed JSON events and periodic stage heartbeats."""

    def __init__(self, *, interval_seconds: float = 60.0, prefix: str = "SURFACE_PROGRESS") -> None:
        self.interval_seconds = max(float(interval_seconds), 1.0)
        self.prefix = prefix
        self.started = time.monotonic()

    def emit(self, event: str, **fields: object) -> None:
        payload = {
            "event": event,
            "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "pid": os.getpid(),
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            **fields,
        }
        print(f"{self.prefix} {json.dumps(payload, sort_keys=True)}", flush=True)

    @contextmanager
    def stage(self, name: str, **fields: object) -> Iterator[None]:
        stop = threading.Event()
        stage_started = time.monotonic()
        self.emit("stage_start", stage=name, **fields)

        def heartbeat() -> None:
            while not stop.wait(self.interval_seconds):
                self.emit(
                    "heartbeat", stage=name,
                    stage_elapsed_seconds=round(time.monotonic() - stage_started, 3),
                    **fields,
                )

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield
        except BaseException as error:
            self.emit(
                "stage_error", stage=name,
                stage_elapsed_seconds=round(time.monotonic() - stage_started, 3),
                error_type=type(error).__name__, message=str(error), **fields,
            )
            raise
        finally:
            stop.set()
            thread.join(timeout=1.0)
        self.emit(
            "stage_complete", stage=name,
            stage_elapsed_seconds=round(time.monotonic() - stage_started, 3),
            **fields,
        )
