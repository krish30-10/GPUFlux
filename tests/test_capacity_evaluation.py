import pytest
from gpuflux.capacity_evaluation import (
    evaluate_capacity_frontier, matched_reactive_comparison, summarize,
)
from gpuflux.memory_scheduler import SchedulerConfig, DemandStep


def test_frontier_has_all_floors_and_static():
    cfg = SchedulerConfig(4, 40, 30)
    steps = [DemandStep(1, 3), DemandStep(3, 1), DemandStep(1)]
    records = evaluate_capacity_frontier(steps, cfg)
    assert len(records) == 4 * 3 + 1
    assert all(r["total_demand"] == 5 for r in records)
    assert all(r["total_served"] + r["total_shortfall"] == 5 for r in records)
    assert all(r["gpu_steps"] >= 3 for r in records)


def test_matched_comparison_reports_budget_gap():
    records = [
        {"policy": "memory_aware_predictive", "min_active_gpus": 1,
         "gpu_steps": 10, "served_fraction": .9},
        {"policy": "reactive", "min_active_gpus": 1,
         "gpu_steps": 8, "served_fraction": .8},
        {"policy": "reactive", "min_active_gpus": 2,
         "gpu_steps": 12, "served_fraction": 1.0},
    ]
    result = matched_reactive_comparison(records)
    assert result["matched"] is False
    assert result["unused_budget_gpu_steps"] == 2
    assert result["served_fraction_difference"] == pytest.approx(.1)


def test_no_reactive_budget_match():
    records = [
        {"policy": "memory_aware_predictive", "min_active_gpus": 1,
         "gpu_steps": 2, "served_fraction": .5},
        {"policy": "reactive", "min_active_gpus": 1,
         "gpu_steps": 5, "served_fraction": .8},
    ]
    assert matched_reactive_comparison(records)["matched"] is False


def test_empty_replay_rejected():
    with pytest.raises(ValueError):
        summarize([])
