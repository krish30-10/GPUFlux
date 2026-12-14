import pytest

from gpuflux.multi_model_placement import (
    ModelSpec, MultiModelStep, PlacementConfig,
    simulate_multi_model, summarize_multi_model,
)


def models():
    return [ModelSpec("chat", 20, 4), ModelSpec("embed", 10, 6),
            ModelSpec("rerank", 15, 3)]


def test_packed_models_respect_per_gpu_memory():
    rows = simulate_multi_model(
        models(), [MultiModelStep({"chat": 4, "embed": 6})],
        PlacementConfig(2, 30), policy="reactive")
    assert all(v <= 30 for v in rows[0]["memory_used_gib_by_gpu"])


def test_predictive_uses_next_step_forecast_not_future_actual():
    steps = [MultiModelStep({"chat": 0}, {"chat": 4}),
             MultiModelStep({"chat": 4}, {"chat": 0})]
    rows = simulate_multi_model(
        [ModelSpec("chat", 20, 4)], steps, PlacementConfig(1, 30),
        policy="predictive")
    assert rows[0]["resident_replicas"] == 1
    assert rows[1]["total_served"] == 0


def test_model_larger_than_gpu_is_rejected():
    with pytest.raises(ValueError, match="individual GPU"):
        simulate_multi_model([ModelSpec("large", 40, 1)],
            [MultiModelStep({"large": 1})], PlacementConfig(2, 30),
            policy="reactive")


def test_unknown_model_demand_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        simulate_multi_model(models(), [MultiModelStep({"other": 1})],
            PlacementConfig(2, 30), policy="reactive")


def test_demand_accounting_and_summary():
    rows = simulate_multi_model(models(),
        [MultiModelStep({"chat": 8, "embed": 6, "rerank": 3})] * 3,
        PlacementConfig(3, 30), policy="reactive")
    summary = summarize_multi_model(rows)
    assert summary["total_demand"] == pytest.approx(
        summary["total_served"] + summary["total_shortfall"])
    assert 0 <= summary["served_fraction"] <= 1
