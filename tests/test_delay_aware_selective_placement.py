import pytest

from gpuflux.delay_aware_selective_placement import (
    build_delay_aware_review_flags,
    lead_time_disagreement_score,
    simulate_delay_aware_selective_placement,
    summarize_delay_aware_selective_placement,
)
from gpuflux.migration_placement import simulate_migration_placement
from gpuflux.migration_robustness import build_switching_workload
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def test_delay_weighted_disagreement_increases_with_load_delay():
    current = {"chat": 4.0, "embed": 0.0}
    lead = {"chat": 0.0, "embed": 4.0}
    one_step = lead_time_disagreement_score(
        current, lead, ["chat", "embed"], load_delay_steps=0
    )
    two_step = lead_time_disagreement_score(
        current, lead, ["chat", "embed"], load_delay_steps=1
    )
    assert one_step == pytest.approx(2.0)
    assert two_step == pytest.approx(4.0)


def test_review_gate_uses_lead_forecast_and_delay():
    steps = build_switching_workload(steps=6, burst_length=2)
    lead = [
        {"chat": 0.0, "embed": 4.0} if i == 0 else dict(step.forecast_next or {})
        for i, step in enumerate(steps)
    ]
    flags, scores = build_delay_aware_review_flags(
        steps, lead, ["chat", "embed"],
        load_delay_steps=1, review_threshold=1.0,
    )
    assert flags[0] is True
    assert scores[0] == pytest.approx(4.0)


def test_delay_aware_reservation_activates_at_forecast_target_step():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = build_switching_workload(steps=6, burst_length=2)
    lead = [
        {"chat": 0.0, "embed": 4.0} if i == 0 else dict(step.forecast_next or {})
        for i, step in enumerate(steps)
    ]
    rows = simulate_delay_aware_selective_placement(
        models, steps, lead, PlacementConfig(2, 8),
        review_threshold=1.0, load_delay_steps=1,
    )
    assert rows[0]["capacity_reservation_active"] is True
    assert rows[0]["requested_placement"] is not None
    assert rows[2]["event"] == "placement_activated"
    assert rows[2]["total_served"] == pytest.approx(4.0)
    assert rows[2]["total_shortfall"] == pytest.approx(0.0)


def test_delay_aware_policy_reports_memory_and_service_accounting():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = build_switching_workload(steps=12, burst_length=3)
    lead = [dict(step.forecast_next or {}) for step in steps]
    rows = simulate_delay_aware_selective_placement(
        models, steps, lead, PlacementConfig(2, 8),
        review_threshold=0.5, load_delay_steps=2,
    )
    summary = summarize_delay_aware_selective_placement(rows)
    assert summary["peak_transient_memory_gib"] <= 8
    assert summary["total_demand"] == pytest.approx(
        summary["total_served"] + summary["total_shortfall"]
    )
    assert summary["capacity_reservation_steps"] == summary["risk_review_steps"]
    assert summary["forecast_horizon_steps"] == 3


def test_high_threshold_falls_back_to_current_demand():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = build_switching_workload(steps=6, burst_length=2)
    lead = [
        {"chat": 0.0, "embed": 4.0} if i == 0 else dict(step.forecast_next or {})
        for i, step in enumerate(steps)
    ]
    rows = simulate_delay_aware_selective_placement(
        models, steps, lead, PlacementConfig(2, 8),
        review_threshold=100.0, load_delay_steps=1,
    )
    assert not any(row["risk_review_active"] for row in rows)
    assert all(row["placement_basis"] == "current_demand" for row in rows)


def test_invalid_lead_forecast_inputs_are_rejected():
    steps = build_switching_workload(steps=4, burst_length=2)
    with pytest.raises(ValueError, match="match the number"):
        build_delay_aware_review_flags(
            steps, [], ["chat", "embed"],
            load_delay_steps=1, review_threshold=0.5,
        )
    with pytest.raises(ValueError, match="nonnegative and finite"):
        build_delay_aware_review_flags(
            steps, [{"chat": -1.0}] + [{} for _ in steps[1:]],
            ["chat", "embed"], load_delay_steps=1, review_threshold=0.5,
        )
    with pytest.raises(ValueError, match="nonnegative and finite"):
        build_delay_aware_review_flags(
            steps, [{} for _ in steps], ["chat", "embed"],
            load_delay_steps=1, review_threshold=float("inf"),
        )
