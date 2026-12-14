import pytest

from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.temporal_placement import (
    simulate_temporal_placement, summarize_temporal_placement,
)


def test_reactive_keeps_old_placement_until_load_finishes():
    models = [ModelSpec("chat", 20, 4)]
    steps = [MultiModelStep({"chat": 0}), MultiModelStep({"chat": 8}),
             MultiModelStep({"chat": 8}), MultiModelStep({"chat": 8})]
    rows = simulate_temporal_placement(
        models, steps, PlacementConfig(2, 30), policy="reactive",
        load_delay_steps=1)
    assert rows[1]["total_served"] == 0
    assert rows[2]["total_served"] == 0
    assert rows[3]["total_served"] == 8


def test_predictive_forecast_can_prepare_before_burst():
    models = [ModelSpec("chat", 20, 4)]
    steps = [MultiModelStep({"chat": 0}, {"chat": 8}),
             MultiModelStep({"chat": 8}, {"chat": 8}),
             MultiModelStep({"chat": 8}, {"chat": 8}),
             MultiModelStep({"chat": 8}, {"chat": 8})]
    rows = simulate_temporal_placement(
        models, steps, PlacementConfig(2, 30), policy="predictive",
        load_delay_steps=0)
    # A forecast issued at step 0 for step 1 is ready at the start of
    # step 1 when load_delay_steps=0; it should serve the burst immediately.
    assert rows[0]["total_served"] == 0
    assert rows[1]["total_served"] == 8
    assert rows[1]["event"] == "placement_activated"


def test_static_reference_uses_peak_replay_demand():
    models = [ModelSpec("chat", 20, 4)]
    steps = [MultiModelStep({"chat": 0}), MultiModelStep({"chat": 8})]
    rows = simulate_temporal_placement(
        models, steps, PlacementConfig(2, 30), policy="static")
    assert rows[0]["total_served"] == 0
    assert rows[1]["total_served"] == 8


def test_memory_and_demand_accounting_hold():
    models = [ModelSpec("chat", 20, 4), ModelSpec("embed", 10, 5)]
    steps = [MultiModelStep({"chat": 8, "embed": 5})] * 4
    rows = simulate_temporal_placement(
        models, steps, PlacementConfig(3, 30), policy="reactive")
    summary = summarize_temporal_placement(rows)
    assert summary["total_demand"] == pytest.approx(
        summary["total_served"] + summary["total_shortfall"])
    assert summary["peak_gpu_memory_gib"] <= 30
