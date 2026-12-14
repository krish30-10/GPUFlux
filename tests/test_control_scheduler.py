from types import SimpleNamespace

import pytest

from gpuflux.control_scheduler import PredictiveControlScheduler


class FakeController:
    def __init__(self, window=15.0):
        self.gateway = SimpleNamespace(
            forecaster=SimpleNamespace(
                config=SimpleNamespace(observation_window_seconds=window)
            )
        )
        self.calls = []

    def tick(self, *, now_s, dry_run):
        result = {"now_s": now_s, "dry_run": dry_run}
        self.calls.append(result)
        return result


def test_scheduler_defaults_to_observation_window_and_dry_run():
    controller = FakeController(window=15)
    scheduler = PredictiveControlScheduler(controller=controller, clock=lambda: 42)

    assert scheduler.interval_seconds == 15
    assert scheduler.dry_run is True

    result = scheduler.run_once()

    assert result == {"now_s": 42, "dry_run": True}
    assert scheduler.tick_count == 1
    assert scheduler.last_error is None


def test_scheduler_allows_explicit_interval_and_mutating_mode():
    controller = FakeController()
    scheduler = PredictiveControlScheduler(
        controller=controller,
        interval_seconds=12,
        dry_run=False,
        clock=lambda: 99,
    )

    result = scheduler.run_once()

    assert scheduler.interval_seconds == 12
    assert result["dry_run"] is False
    assert controller.calls == [result]


def test_scheduler_rejects_nonpositive_interval():
    with pytest.raises(ValueError, match="interval_seconds"):
        PredictiveControlScheduler(
            controller=FakeController(),
            interval_seconds=0,
        )
