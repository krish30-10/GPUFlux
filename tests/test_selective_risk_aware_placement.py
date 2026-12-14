import pytest

from gpuflux.migration_robustness import build_switching_workload
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig
from gpuflux.selective_risk_aware_placement import (
    build_selective_review_flags,
    simulate_selective_risk_aware_placement,
    summarize_selective_risk_aware_placement,
)


def test_review_gate_is_mixed_for_perfect_switching_forecast():
    steps = build_switching_workload(steps=12, burst_length=3, forecast_factor=1.0)
    flags, scores = build_selective_review_flags(
        steps, ["chat", "embed"], review_threshold=0.5
    )
    assert any(flags)
    assert not all(flags)
    assert len(scores) == len(steps)


def test_underforecast_gate_is_selective_at_declared_threshold():
    steps = build_switching_workload(steps=12, burst_length=3, forecast_factor=0.75)
    flags, _ = build_selective_review_flags(
        steps, ["chat", "embed"], review_threshold=0.5
    )
    assert any(flags)
    assert not all(flags)


def test_high_threshold_falls_back_and_low_threshold_reviews_more():
    steps = build_switching_workload(steps=12, burst_length=3, forecast_factor=1.0)
    low, _ = build_selective_review_flags(steps, ["chat", "embed"], review_threshold=0.5)
    high, _ = build_selective_review_flags(steps, ["chat", "embed"], review_threshold=3.0)
    assert sum(low) > sum(high)
    assert not any(high)


def test_selective_policy_reports_mixed_activity_and_memory_bound():
    models = [ModelSpec("chat", 20, 4), ModelSpec("embed", 10, 4)]
    steps = build_switching_workload(steps=12, burst_length=3, forecast_factor=1.0)
    rows = simulate_selective_risk_aware_placement(
        models, steps, PlacementConfig(2, 30),
        review_threshold=0.5, load_delay_steps=0,
    )
    summary = summarize_selective_risk_aware_placement(rows)
    assert 0 < summary["risk_review_steps"] < len(steps)
    assert 0 < summary["reactive_fallback_steps"] < len(steps)
    assert summary["peak_transient_memory_gib"] <= 30
    assert summary["total_demand"] == pytest.approx(
        summary["total_served"] + summary["total_shortfall"]
    )


def test_threshold_and_empty_inputs_are_validated():
    steps = build_switching_workload(steps=4, burst_length=2)
    with pytest.raises(ValueError, match="nonnegative"):
        build_selective_review_flags(steps, ["chat", "embed"], review_threshold=-0.1)
    with pytest.raises(ValueError, match="at least one"):
        build_selective_review_flags([], ["chat"], review_threshold=0.5)
