"""Migration-aware multi-model placement with transient GPU memory accounting.

Synthetic research simulator. It compares make-before-break loading with a
break-before-make fallback when old and new replicas cannot coexist in memory.
"""
from __future__ import annotations
from collections import Counter
from typing import Sequence
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig, _pack


def _memory(placement, by_name):
    return [sum(by_name[n].memory_gib for n in gpu) for gpu in placement]


def _retained(old, target):
    result = []
    for old_gpu, new_gpu in zip(old, target):
        counts = Counter(new_gpu)
        kept = []
        for name in old_gpu:
            if counts[name]:
                kept.append(name)
                counts[name] -= 1
        result.append(kept)
    return result


def simulate_migration_placement(models: Sequence[ModelSpec],
        steps: Sequence[MultiModelStep], config: PlacementConfig, *,
        policy: str, load_delay_steps: int = 1) -> list[dict]:
    """Replay placement with transient memory checks and MBB/BBM transitions."""
    if policy not in {"static", "reactive", "predictive"}:
        raise ValueError("Unknown policy")
    if not models or not steps:
        raise ValueError("At least one model and one step are required")
    if not isinstance(load_delay_steps, int) or load_delay_steps < 0:
        raise ValueError("load_delay_steps must be a nonnegative integer")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    by_name = {m.name: m for m in models}
    if any(m.memory_gib > config.gpu_memory_gib for m in models):
        raise ValueError("Every model must fit on an individual GPU")
    known = set(names)
    for step in steps:
        if set(step.demand) - known or set(step.forecast_next or {}) - known:
            raise ValueError("Step contains demand for an unknown model")
    peak = {n: max(s.demand.get(n, 0.0) for s in steps) for n in names}
    active = _pack(models, peak, config) if policy == "static" else [[] for _ in range(config.gpu_count)]
    pending = None
    rows = []

    def capacities(placement):
        result = {n: 0.0 for n in names}
        for gpu in placement:
            for name in gpu:
                result[name] += by_name[name].compute_per_replica
        return result

    for index, step in enumerate(steps):
        event, mode = "none", "none"
        if pending is not None and pending[0] <= index:
            active = pending[1]
            event, mode = "placement_activated", pending[2]
            pending = None
        service_placement = [list(gpu) for gpu in active]
        service_memory = _memory(active, by_name)
        actual = {n: step.demand.get(n, 0.0) for n in names}
        cap = capacities(active)
        served = {n: min(actual[n], cap[n]) for n in names}
        shortfall = {n: actual[n] - served[n] for n in names}
        requested = None
        transient = _memory(active, by_name)

        if policy != "static" and pending is None:
            if policy == "reactive":
                sizing = actual
            else:
                forecasts = step.forecast_next or {}
                sizing = {n: forecasts.get(n, actual[n]) for n in names}
            target = _pack(models, sizing, config)
            if target != active:
                old_mem = _memory(active, by_name)
                additions = []
                for gpu_index, target_gpu in enumerate(target):
                    old_counts = Counter(active[gpu_index])
                    add = []
                    for name, count in (Counter(target_gpu) - old_counts).items():
                        add.extend([name] * count)
                    additions.append(add)
                mbb = [old_mem[i] + sum(by_name[n].memory_gib for n in additions[i])
                       for i in range(config.gpu_count)]
                if all(v <= config.gpu_memory_gib + 1e-9 for v in mbb):
                    mode, transient = "make_before_break", mbb
                else:
                    mode = "break_before_make"
                    active = _retained(active, target)
                    transient = _memory(active, by_name)
                pending = (index + 1 + load_delay_steps, target, mode)
                requested = [list(g) for g in target]

        if any(v > config.gpu_memory_gib + 1e-9 for v in transient):
            raise AssertionError("Transient placement exceeds GPU memory")
        rows.append({
            "step": index, "policy": policy, "load_delay_steps": load_delay_steps,
            "serving_placement": service_placement,
            "requested_placement": requested,
            "serving_gpu_steps": sum(bool(g) for g in service_placement),
            "resident_replica_steps": sum(len(g) for g in service_placement),
            "memory_used_gib_by_gpu": service_memory,
            "transient_memory_gib_by_gpu": transient,
            "peak_transient_memory_gib": max(transient, default=0.0),
            "demand_by_model": actual, "served_by_model": served,
            "shortfall_by_model": shortfall,
            "total_demand": sum(actual.values()), "total_served": sum(served.values()),
            "total_shortfall": sum(shortfall.values()),
            "pending_ready_step": pending[0] if pending else None,
            "migration_mode": mode, "event": event,
        })
    return rows


def summarize_migration_placement(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty migration replay")
    demand = sum(r["total_demand"] for r in rows)
    served = sum(r["total_served"] for r in rows)
    shortfall = sum(r["total_shortfall"] for r in rows)
    if abs(demand - served - shortfall) > 1e-8:
        raise AssertionError("Demand accounting mismatch")
    return {
        "steps": len(rows), "total_demand": demand, "total_served": served,
        "total_shortfall": shortfall,
        "served_fraction": served / demand if demand else 1.0,
        "serving_gpu_steps": sum(r["serving_gpu_steps"] for r in rows),
        "resident_replica_steps": sum(r["resident_replica_steps"] for r in rows),
        "make_before_break_requests": sum(r["migration_mode"] == "make_before_break" for r in rows),
        "break_before_make_requests": sum(r["migration_mode"] == "break_before_make" for r in rows),
        "placement_activations": sum(r["event"] == "placement_activated" for r in rows),
        "peak_transient_memory_gib": max(r["peak_transient_memory_gib"] for r in rows),
    }
