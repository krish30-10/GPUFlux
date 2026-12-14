import pytest

from gpuflux.migration_robustness import (
    build_switching_workload, evaluate_migration_robustness,
)
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig


def test_workload_forecast_is_next_step_and_scaled():
    rows = build_switching_workload(steps=3, burst_length=1, forecast_factor=0.75)
    assert rows[0].demand == {"chat": 4.0, "embed": 0.0}
    assert rows[0].forecast_next == {"chat": 0.0, "embed": 3.0}


def test_robustness_grid_is_complete_and_accounted():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    rows = evaluate_migration_robustness(
        models, PlacementConfig(1, 8),
        forecast_scenarios={"perfect": 1.0, "under": 0.75},
        delays=(0, 1), steps=12, burst_length=3,
    )
    assert len(rows) == 2 * 2 * 2
    for row in rows:
        assert row["total_demand"] == pytest.approx(
            row["total_served"] + row["total_shortfall"]
        )
        assert row["peak_transient_memory_gib"] <= 8
        assert row["service_gap_steps"] <= row["steps"]


def test_invalid_forecast_factor_rejected():
    with pytest.raises(ValueError):
        build_switching_workload(forecast_factor=-0.1)
