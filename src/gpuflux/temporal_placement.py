"""Temporal multi-model placement with explicit model-load delay.

Synthetic simulator only: existing serving placement remains active while a
replacement placement is prepared. A requested placement becomes serving only
after the configured number of complete steps. No production SLO claims.
"""
from __future__ import annotations

from math import isfinite
from typing import Sequence

from .multi_model_placement import (
    ModelSpec, MultiModelStep, PlacementConfig, _pack,
)


def simulate_temporal_placement(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    config: PlacementConfig,
    *,
    policy: str,
    load_delay_steps: int = 1,
) -> list[dict]:
    """Replay static, reactive, or predictive placement with delayed activation.

    At step t, the current placement serves actual demand. Then the controller
    requests a placement for a future step: reactive uses demand observed at t;
    predictive uses forecast_next issued at t (falling back per model to current
    demand). A requested placement activates at t + 1 + load_delay_steps.
    The old placement serves until activation. Only one transition may be
    pending; intervening requests are not queued. This deliberately simple
    rule makes transition delay and stale-placement exposure observable.

    The simulator assumes make-before-break is unnecessary: old placement
    remains serving while the new placement is prepared in an abstract external
    loading phase. It checks the memory feasibility of each complete placement,
    but does not model transient overlap memory or copy bandwidth.
    """
    if policy not in {"static", "reactive", "predictive"}:
        raise ValueError("Unknown policy")
    if not models or not steps:
        raise ValueError("At least one model and one step are required")
    if not isinstance(load_delay_steps, int) or load_delay_steps < 0:
        raise ValueError("load_delay_steps must be a nonnegative integer")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    if any(m.memory_gib > config.gpu_memory_gib for m in models):
        raise ValueError("Every model must fit on an individual GPU")
    known = set(names)
    for step in steps:
        if set(step.demand) - known or set(step.forecast_next or {}) - known:
            raise ValueError("Step contains demand for an unknown model")

    peak = {name: max(s.demand.get(name, 0.0) for s in steps) for name in names}
    active = _pack(models, peak, config) if policy == "static" else [
        [] for _ in range(config.gpu_count)
    ]
    pending = None  # (ready_step, placement)
    rows = []

    def placement_stats(placement):
        served = {name: 0.0 for name in names}
        memory = [0.0] * config.gpu_count
        by_name = {m.name: m for m in models}
        for gpu, residents in enumerate(placement):
            for name in residents:
                model = by_name[name]
                served[name] += model.compute_per_replica
                memory[gpu] += model.memory_gib
        if any(value > config.gpu_memory_gib + 1e-9 for value in memory):
            raise AssertionError("Placement exceeds physical GPU memory")
        return served, memory

    for i, step in enumerate(steps):
        event = "none"
        if pending is not None and pending[0] <= i:
            active = pending[1]
            pending = None
            event = "placement_activated"

        capacity, memory = placement_stats(active)
        actual = {name: step.demand.get(name, 0.0) for name in names}
        served = {name: min(actual[name], capacity[name]) for name in names}
        shortfall = {name: actual[name] - served[name] for name in names}

        requested = None
        ready_step = None
        if policy != "static" and pending is None:
            if policy == "reactive":
                sizing = actual
            else:
                forecasts = step.forecast_next or {}
                sizing = {name: forecasts.get(name, actual[name]) for name in names}
            requested = _pack(models, sizing, config)
            if requested != active:
                ready_step = i + 1 + load_delay_steps
                pending = (ready_step, requested)

        rows.append({
            "step": i,
            "policy": policy,
            "load_delay_steps": load_delay_steps,
            "serving_placement": [list(x) for x in active],
            "requested_placement": (
                [list(x) for x in requested] if requested is not None else None
            ),
            "serving_gpu_steps": sum(bool(x) for x in active),
            "resident_replica_steps": sum(len(x) for x in active),
            "memory_used_gib_by_gpu": memory,
            "max_memory_used_gib": max(memory, default=0.0),
            "demand_by_model": actual,
            "served_by_model": served,
            "shortfall_by_model": shortfall,
            "total_demand": sum(actual.values()),
            "total_served": sum(served.values()),
            "total_shortfall": sum(shortfall.values()),
            "pending_ready_step": pending[0] if pending else None,
            "event": event,
        })
    return rows


def summarize_temporal_placement(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty temporal replay")
    demand = sum(r["total_demand"] for r in rows)
    served = sum(r["total_served"] for r in rows)
    shortfall = sum(r["total_shortfall"] for r in rows)
    if abs(demand - served - shortfall) > 1e-8:
        raise AssertionError("Demand accounting mismatch")
    return {
        "steps": len(rows),
        "total_demand": demand,
        "total_served": served,
        "total_shortfall": shortfall,
        "served_fraction": served / demand if demand else 1.0,
        "serving_gpu_steps": sum(r["serving_gpu_steps"] for r in rows),
        "resident_replica_steps": sum(r["resident_replica_steps"] for r in rows),
        "placement_activations": sum(r["event"] == "placement_activated" for r in rows),
        "peak_gpu_memory_gib": max(r["max_memory_used_gib"] for r in rows),
    }
