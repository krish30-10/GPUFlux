import pytest
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.migration_placement import simulate_migration_placement, summarize_migration_placement


def test_make_before_break_when_transient_memory_fits():
    models = [ModelSpec("chat", 4, 4)]
    steps = [MultiModelStep({"chat": 0}, {"chat": 8}),
             MultiModelStep({"chat": 8}, {"chat": 8}),
             MultiModelStep({"chat": 8}, {"chat": 8})]
    rows = simulate_migration_placement(models, steps, PlacementConfig(2, 12),
        policy="predictive", load_delay_steps=0)
    assert rows[0]["migration_mode"] == "make_before_break"
    assert rows[0]["peak_transient_memory_gib"] <= 12
    assert rows[1]["total_served"] == 8


def test_break_before_make_when_overlap_exceeds_memory():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    # First load chat; then request an embed-only placement while chat is
    # resident. With one loading step, BBM must evict chat and expose a
    # one-step service gap before embed activates.
    steps = [MultiModelStep({"chat": 4}, {"chat": 4}),
             MultiModelStep({"chat": 4}, {"embed": 4}),
             MultiModelStep({"embed": 4}, {"embed": 4}),
             MultiModelStep({"embed": 4}, {"embed": 4})]
    rows = simulate_migration_placement(models, steps, PlacementConfig(1, 8),
        policy="predictive", load_delay_steps=1)
    assert rows[1]["migration_mode"] == "break_before_make"
    assert rows[1]["serving_placement"] == [["chat"]]
    assert rows[1]["peak_transient_memory_gib"] <= 8
    assert rows[2]["total_served"] == 0
    assert rows[3]["total_served"] == 4


def test_transient_memory_never_exceeds_capacity():
    models = [ModelSpec("a", 7, 4), ModelSpec("b", 6, 4)]
    steps = [MultiModelStep({"a": 4}, {"b": 4}),
             MultiModelStep({"b": 4}, {"b": 4}),
             MultiModelStep({"a": 4}, {"a": 4})]
    rows = simulate_migration_placement(models, steps, PlacementConfig(2, 10),
        policy="predictive", load_delay_steps=1)
    assert all(max(r["transient_memory_gib_by_gpu"]) <= 10 for r in rows)


def test_summary_demand_accounting():
    models = [ModelSpec("chat", 4, 4)]
    rows = simulate_migration_placement(models, [MultiModelStep({"chat": 4})] * 4,
        PlacementConfig(2, 8), policy="reactive")
    summary = summarize_migration_placement(rows)
    assert summary["total_demand"] == pytest.approx(
        summary["total_served"] + summary["total_shortfall"])


def test_invalid_delay_rejected():
    with pytest.raises(ValueError):
        simulate_migration_placement([ModelSpec("chat", 4, 4)],
            [MultiModelStep({"chat": 1})], PlacementConfig(1, 8),
            policy="reactive", load_delay_steps=-1)
