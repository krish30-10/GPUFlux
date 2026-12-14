import pytest

from gpuflux.forecast_margin import (
    apply_forecast_margin, build_threshold_workload,
    evaluate_forecast_margin_sensitivity,
)
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def test_threshold_workload_makes_underforecast_cross_replica_boundary():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    config = PlacementConfig(2, 8)
    under = build_threshold_workload(
        steps=6, burst_length=3, forecast_factor=0.75, demand_level=5
    )
    raw = evaluate_forecast_margin_sensitivity(
        models, config, forecast_scenarios={"under": 0.75},
        margins=(0.0, 0.25), delays=(0,), steps=6, burst_length=3,
    )
    assert len(raw) == 2
    assert raw[0]["total_served"] < raw[1]["total_served"]
    # Step 0 forecasts the continuation of the chat burst; step 2 forecasts
    # the transition into the embed burst at the next time step.
    assert under[0].forecast_next["chat"] == pytest.approx(3.75)
    assert under[2].forecast_next["embed"] == pytest.approx(3.75)


def test_margin_transforms_forecasts_not_observed_demand():
    steps = [MultiModelStep({"chat": 5}, {"embed": 3.75})]
    adjusted = apply_forecast_margin(steps, 0.25)
    assert adjusted[0].demand == steps[0].demand
    assert adjusted[0].forecast_next["embed"] == pytest.approx(4.6875)


def test_margin_grid_preserves_memory_and_demand_accounting():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    rows = evaluate_forecast_margin_sensitivity(
        models, PlacementConfig(2, 8), margins=(0, 0.25),
        delays=(0, 1), steps=12, burst_length=3,
    )
    assert len(rows) == 3 * 2 * 2
    for row in rows:
        assert row["total_demand"] == pytest.approx(
            row["total_served"] + row["total_shortfall"]
        )
        assert row["peak_transient_memory_gib"] <= 8


@pytest.mark.parametrize("margin", [-0.1, float("inf")])
def test_invalid_margin_rejected(margin):
    with pytest.raises(ValueError):
        apply_forecast_margin([MultiModelStep({"chat": 1})], margin)
