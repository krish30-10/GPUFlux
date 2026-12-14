"""Capacity-matched evaluation of synthetic scheduling policies.

Do not interpret compute-unit shortfall as measured latency or SLO failure.
"""
from __future__ import annotations
from dataclasses import replace
from math import isfinite
from typing import Sequence

from .memory_scheduler import DemandStep, SchedulerConfig, simulate


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty replay")
    demand = sum(r["demand_compute_units"] for r in rows)
    served = sum(r["served_compute_units"] for r in rows)
    shortfall = sum(r["shortfall_compute_units"] for r in rows)
    gpu_steps = sum(r["serving_gpus"] for r in rows)
    if abs(demand - served - shortfall) > 1e-8:
        raise AssertionError("Demand accounting mismatch")
    return {
        "total_demand": demand,
        "total_served": served,
        "total_shortfall": shortfall,
        "gpu_steps": gpu_steps,
        "served_fraction": served / demand if demand else 1.0,
    }


def evaluate_capacity_frontier(
    steps: Sequence[DemandStep],
    config: SchedulerConfig,
) -> list[dict]:
    """Sweep identical min-active GPU settings for all dynamic policies.

    Every result uses the same demand, physical maximum, model memory and
    delays. Compare only at matched GPU-step budgets, not merely by policy.
    """
    if not steps:
        raise ValueError("At least one step is required")
    records = []
    for floor in range(1, config.gpu_count + 1):
        setting = replace(config, min_active_gpus=floor)
        for policy in ("reactive", "predictive", "memory_aware_predictive"):
            rows = simulate(steps, setting, policy=policy)
            records.append({
                "policy": policy,
                "min_active_gpus": floor,
                **summarize(rows),
            })
    static_rows = simulate(steps, config, policy="static")
    records.append({
        "policy": "static",
        "min_active_gpus": config.gpu_count,
        **summarize(static_rows),
    })
    return records


def matched_reactive_comparison(
    records: Sequence[dict], *,
    target_policy: str = "memory_aware_predictive",
    target_floor: int = 1,
) -> dict:
    """Compare with nearest reactive point within the target GPU-step budget.

    If no reactive point fits the budget, return an explicit unmatched result.
    The reactive floor sweep is a baseline family, not an optimized controller.
    """
    targets = [
        r for r in records if r["policy"] == target_policy
        and r["min_active_gpus"] == target_floor
    ]
    if len(targets) != 1:
        raise ValueError("Target policy/floor must identify exactly one result")
    target = targets[0]
    eligible = [
        r for r in records if r["policy"] == "reactive"
        and r["gpu_steps"] <= target["gpu_steps"]
    ]
    if not eligible:
        return {
            "target_policy": target_policy,
            "target_gpu_steps": target["gpu_steps"],
            "matched": False,
            "reason": "No reactive sweep point fits target capacity budget",
        }
    # Select best service subject to capacity, not the nearest floor.
    baseline = max(eligible, key=lambda r: (
        r["served_fraction"], -r["gpu_steps"]
    ))
    return {
        "target_policy": target_policy,
        "target_gpu_steps": target["gpu_steps"],
        "target_served_fraction": target["served_fraction"],
        "reactive_floor": baseline["min_active_gpus"],
        "reactive_gpu_steps": baseline["gpu_steps"],
        "reactive_served_fraction": baseline["served_fraction"],
        "served_fraction_difference": (
            target["served_fraction"] - baseline["served_fraction"]
        ),
        "unused_budget_gpu_steps": (
            target["gpu_steps"] - baseline["gpu_steps"]
        ),
        "matched": baseline["gpu_steps"] == target["gpu_steps"],
        "reason": (
            "Exact GPU-step budget" if baseline["gpu_steps"] == target["gpu_steps"]
            else "Reactive baseline below target budget; NOT exactly matched"
        ),
    }
