import pytest

from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.risk_aware_placement import (
    simulate_risk_aware_placement,
    summarize_risk_aware_placement,
)


def test_review_flag_enables_forecast_and_false_flag_uses_current_demand():
    models = [ModelSpec("chat", 20, 4)]
    steps = [
        MultiModelStep({"chat": 0}, {"chat": 8}),
        MultiModelStep({"chat": 0}, {"chat": 8}),
        MultiModelStep({"chat": 8}, {"chat": 8}),
    ]
    rows = simulate_risk_aware_placement(
        models, steps, PlacementConfig(2, 30),
        risk_review_flags=[True, False, True], load_delay_steps=0,
    )
    assert rows[0]["placement_basis"] == "forecast"
    assert rows[1]["placement_basis"] == "current_demand"
    assert rows[2]["placement_basis"] == "forecast"
    assert all(r["peak_transient_memory_gib"] <= 30 for r in rows)


def test_all_false_flags_match_reactive_migration_service():
    from gpuflux.migration_placement import simulate_migration_placement

    models = [ModelSpec("chat", 20, 4), ModelSpec("embed", 10, 4)]
    steps = [
        MultiModelStep({"chat": 4, "embed": 0}, {"chat": 0, "embed": 4}),
        MultiModelStep({"chat": 0, "embed": 4}, {"chat": 4, "embed": 0}),
        MultiModelStep({"chat": 4, "embed": 0}, {"chat": 0, "embed": 4}),
    ]
    cfg = PlacementConfig(2, 30)
    gated = simulate_risk_aware_placement(
        models, steps, cfg, risk_review_flags=[False] * len(steps),
        load_delay_steps=1,
    )
    reactive = simulate_migration_placement(
        models, steps, cfg, policy="reactive", load_delay_steps=1,
    )
    assert [r["total_served"] for r in gated] == [
        r["total_served"] for r in reactive
    ]


def test_review_flag_length_and_type_are_validated():
    models = [ModelSpec("chat", 8, 4)]
    steps = [MultiModelStep({"chat": 1}, {"chat": 2})]
    cfg = PlacementConfig(1, 8)
    with pytest.raises(ValueError, match="exactly one"):
        simulate_risk_aware_placement(
            models, steps, cfg, risk_review_flags=[]
        )
    with pytest.raises(ValueError, match="booleans"):
        simulate_risk_aware_placement(
            models, steps, cfg, risk_review_flags=[1]
        )


def test_summary_reports_review_and_fallback_steps():
    models = [ModelSpec("chat", 8, 4)]
    steps = [MultiModelStep({"chat": 1}, {"chat": 2}) for _ in range(3)]
    rows = simulate_risk_aware_placement(
        models, steps, PlacementConfig(1, 8),
        risk_review_flags=[True, False, True], load_delay_steps=0,
    )
    summary = summarize_risk_aware_placement(rows)
    assert summary["risk_review_steps"] == 2
    assert summary["reactive_fallback_steps"] == 1
    assert summary["forecast_enabled_fraction"] == pytest.approx(2 / 3)
