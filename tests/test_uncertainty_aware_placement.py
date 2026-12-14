import pytest

from gpuflux.migration_robustness import build_switching_workload
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.uncertainty_aware_placement import (
    normalized_uncertainty_score,
    simulate_uncertainty_aware_placement,
    summarize_uncertainty_aware_placement,
)


def _inputs(factor=1.0, uncertainty_fraction=0.15):
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = build_switching_workload(steps=12, burst_length=3, forecast_factor=factor)
    uncertainty = [
        {
            name: max((step.forecast_next or {}).get(name, 0.0),
                      step.demand.get(name, 0.0)) * uncertainty_fraction
            for name in ("chat", "embed")
        }
        for step in steps
    ]
    return models, steps, uncertainty, PlacementConfig(2, 8)


def test_uncertainty_score_is_normalized_by_issued_forecast():
    step = MultiModelStep({"chat": 4, "embed": 0}, {"chat": 4, "embed": 0})
    assert normalized_uncertainty_score(
        step, {"chat": 1, "embed": 1}, ["chat", "embed"]
    ) == pytest.approx(0.5)


def test_high_uncertainty_uses_demand_envelope_and_low_uncertainty_uses_upper_bound():
    models, steps, uncertainty, config = _inputs()
    low = simulate_uncertainty_aware_placement(
        models, steps, uncertainty, config,
        uncertainty_threshold=0.01, uncertainty_multiplier=2, load_delay_steps=0,
    )
    high = simulate_uncertainty_aware_placement(
        models, steps, uncertainty, config,
        uncertainty_threshold=2.0, uncertainty_multiplier=2, load_delay_steps=0,
    )
    assert not any(row["uncertainty_review_active"] for row in low)
    assert all(row["uncertainty_review_active"] for row in high)
    assert all(row["placement_basis"] == "demand_envelope_fallback" for row in low)
    assert all(row["placement_basis"] == "upper_forecast_bound" for row in high)
    assert all(row["fallback_strategy"] == "demand_envelope" for row in low)


def test_demand_envelope_preserves_next_model_when_forecast_is_understated():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = [MultiModelStep({"chat": 5, "embed": 0}, {"chat": 0, "embed": 3.75})]
    uncertainty = [{"chat": 0, "embed": 1.25}]
    rows = simulate_uncertainty_aware_placement(
        models, steps, uncertainty, PlacementConfig(2, 8),
        uncertainty_threshold=0.1, uncertainty_multiplier=0.0, load_delay_steps=0,
    )
    assert rows[0]["placement_basis"] == "demand_envelope_fallback"
    assert rows[0]["requested_placement"] is not None
    assert sum(len(gpu) for gpu in rows[0]["requested_placement"]) == 2


def test_summary_accounts_for_forecast_and_fallback_steps():
    models, steps, uncertainty, config = _inputs()
    rows = simulate_uncertainty_aware_placement(
        models, steps, uncertainty, config,
        uncertainty_threshold=0.2, uncertainty_multiplier=1, load_delay_steps=0,
    )
    summary = summarize_uncertainty_aware_placement(rows)
    assert summary["forecast_bound_steps"] + summary["reactive_fallback_steps"] == len(steps)
    assert summary["fallback_strategy"] == "demand_envelope"
    assert summary["peak_transient_memory_gib"] <= config.gpu_memory_gib
    assert summary["total_demand"] == pytest.approx(
        summary["total_served"] + summary["total_shortfall"]
    )


def test_underforecast_upper_bound_can_cross_replica_boundary():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = [
        MultiModelStep({"chat": 5, "embed": 0}, {"chat": 0, "embed": 3.75}),
        MultiModelStep({"chat": 0, "embed": 5}, {"chat": 0, "embed": 3.75}),
    ]
    uncertainty = [{"chat": 0, "embed": 1.25}, {"chat": 0, "embed": 1.25}]
    rows = simulate_uncertainty_aware_placement(
        models, steps, uncertainty, PlacementConfig(2, 8),
        uncertainty_threshold=1.0, uncertainty_multiplier=2.0, load_delay_steps=0,
    )
    assert rows[0]["requested_placement"] is not None
    assert sum(len(gpu) for gpu in rows[0]["requested_placement"]) >= 2


def test_invalid_uncertainty_inputs_are_rejected():
    models, steps, uncertainty, config = _inputs()
    with pytest.raises(ValueError, match="match the number of steps"):
        simulate_uncertainty_aware_placement(
            models, steps, uncertainty[:-1], config, uncertainty_threshold=0.5
        )
    with pytest.raises(ValueError, match="nonnegative and finite"):
        simulate_uncertainty_aware_placement(
            models, steps, uncertainty, config,
            uncertainty_threshold=-0.1,
        )
    invalid = [dict(row) for row in uncertainty]
    invalid[0]["chat"] = float("inf")
    with pytest.raises(ValueError, match="nonnegative and finite"):
        simulate_uncertainty_aware_placement(
            models, steps, invalid, config, uncertainty_threshold=0.5
        )
