"""Periodic predictive control scheduler.

The scheduler closes one demand observation window per interval and invokes
the existing control loop independently of request completion. The default is
dry-run; process mutations require explicit dry_run=False.
"""
from __future__ import annotations

import threading
import time
from typing import Callable


class PredictiveControlScheduler:
    """Run PredictiveControlLoop.tick on a fixed observation cadence."""

    def __init__(
        self,
        *,
        controller,
        interval_seconds: float | None = None,
        dry_run: bool = True,
        clock: Callable[[], float] = time.monotonic,
        on_tick: Callable[[dict], None] | None = None,
    ) -> None:
        configured_window = controller.gateway.forecaster.config.observation_window_seconds
        interval = configured_window if interval_seconds is None else interval_seconds
        if interval <= 0:
            raise ValueError("interval_seconds must be positive")
        self.controller = controller
        self.interval_seconds = float(interval)
        self.dry_run = bool(dry_run)
        self.clock = clock
        self.on_tick = on_tick
        self.last_result: dict | None = None
        self.last_error: Exception | None = None
        self.tick_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> dict:
        """Close one observation window and evaluate/apply its plan."""
        result = self.controller.tick(
            now_s=self.clock(),
            dry_run=self.dry_run,
        )
        self.last_result = result
        self.last_error = None
        self.tick_count += 1
        if self.on_tick is not None:
            self.on_tick(result)
        return result

    def run_forever(self) -> None:
        """Wait one full observation interval between controller ticks."""
        while not self._stop.wait(self.interval_seconds):
            try:
                self.run_once()
            except Exception as exc:  # retain error and keep the scheduler alive
                self.last_error = exc

    def start(self, *, name: str = "gpuflux-predictive-controller") -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("scheduler is already running")
        self._stop.clear()
        self._thread = threading.Thread(
            target=self.run_forever,
            name=name,
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float | None = None) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())
