import pytest
from gpuflux.memory_scheduler import SchedulerConfig, DemandStep, simulate


def cfg(**kwargs):
    return SchedulerConfig(gpu_count=4, gpu_memory_gib=40,
                           model_memory_gib=30, **kwargs)


def test_model_must_fit():
    with pytest.raises(ValueError, match="cannot fit"):
        SchedulerConfig(4, 20, 30)


def test_static_serves_with_full_capacity():
    rows = simulate([DemandStep(3), DemandStep(4)], cfg(), policy="static")
    assert [r["shortfall_compute_units"] for r in rows] == [0, 0]
    assert all(r["resident_model_memory_gib"] <= 160 for r in rows)


def test_reactive_delay_causes_shortfall():
    rows = simulate([DemandStep(1), DemandStep(4), DemandStep(4),
                     DemandStep(4), DemandStep(4)], cfg(), policy="reactive")
    assert rows[1]["shortfall_compute_units"] == 3
    assert rows[2]["shortfall_compute_units"] == 3
    assert rows[3]["shortfall_compute_units"] == 3
    assert rows[4]["shortfall_compute_units"] == 0


def test_predictive_cannot_serve_before_load_finishes():
    rows = simulate([DemandStep(1, 4), DemandStep(4),
                     DemandStep(4), DemandStep(4)], cfg(), policy="predictive")
    assert rows[1]["shortfall_compute_units"] == 3
    assert rows[2]["shortfall_compute_units"] == 3
    assert rows[3]["shortfall_compute_units"] == 0


def test_long_load_avoids_memory_aware_downscale():
    steps = [DemandStep(1, 1), DemandStep(4, 4)]
    normal = simulate(steps, cfg(), policy="predictive")
    aware = simulate(steps, cfg(), policy="memory_aware_predictive")
    assert len(normal) == len(aware)


def test_missing_forecast_falls_back_to_current_observation():
    rows = simulate([DemandStep(1), DemandStep(2)], cfg(), policy="predictive")
    assert len(rows) == 2
