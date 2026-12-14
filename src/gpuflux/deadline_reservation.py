"""Deadline-aware GPU capacity reservation with cancellation and memory guards.

Controlled simulator extension. A reservation pre-admits the *additional* model
replicas required by a forecast for the activation deadline. The reservation
occupies transient memory while the old placement continues serving. If a
newly issued forecast changes the target before activation, the reservation is
cancelled and its memory is released. This models capacity admission, not real
GPU loading bandwidth or a production scheduler.
"""
from __future__ import annotations

from collections import Counter
from math import isfinite
from typing import Mapping, Sequence

from .migration_placement import _memory, _retained
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig, _pack


def _added_replicas(active: list[list[str]], target: list[list[str]]) -> list[list[str]]:
    additions = []
    for old_gpu, new_gpu in zip(active, target):
        counts = Counter(old_gpu)
        add = []
        for name, count in (Counter(new_gpu) - counts).items():
            add.extend([name] * count)
        additions.append(add)
    return additions


def _deadline_target(models: Sequence[ModelSpec], desired: list[list[str]],
                     active: list[list[str]], config: PlacementConfig,
                     by_name: Mapping[str, ModelSpec]) -> list[list[str]] | None:
    """Retain compatible replicas and place additions on genuinely free GPUs."""
    counts = Counter(name for gpu in desired for name in gpu)
    target = [[] for _ in range(config.gpu_count)]
    # Every currently resident replica remains allocated until activation,
    # including replicas that the target will eventually remove. Only memory
    # not occupied by the serving placement is available for make-before-break.
    active_memory = _memory(active, by_name)
    remaining = [
        config.gpu_memory_gib - active_memory[i]
        for i in range(config.gpu_count)
    ]
    for gpu_index, old_gpu in enumerate(active):
        for name in old_gpu:
            if counts[name] > 0:
                target[gpu_index].append(name)
                counts[name] -= 1
    additions = []
    for model in models:
        additions.extend([model.name] * counts[model.name])
    for name in additions:
        candidates = [i for i, free in enumerate(remaining)
                      if free + 1e-9 >= by_name[name].memory_gib]
        if not candidates:
            return None
        gpu_index = min(candidates, key=lambda i: (remaining[i] - by_name[name].memory_gib, i))
        target[gpu_index].append(name)
        remaining[gpu_index] -= by_name[name].memory_gib
    return target


def _reservation_memory(active: list[list[str]], target: list[list[str]],
                        by_name: Mapping[str, ModelSpec]) -> list[float]:
    old = _memory(active, by_name)
    additions = _added_replicas(active, target)
    return [old[i] + sum(by_name[n].memory_gib for n in additions[i])
            for i in range(len(old))]


def simulate_deadline_reservations(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    deadline_forecasts: Sequence[Mapping[str, float]],
    config: PlacementConfig,
    *,
    load_delay_steps: int,
) -> list[dict]:
    """Reserve MBB-feasible capacity for a forecast deadline, refreshing each step.

    A forecast issued at t targets demand at t + load_delay_steps + 1. The
    reservation is cancelled if the next issuance changes the packed target
    before it activates. For safety, this policy rejects transitions that
    cannot fit make-before-break; it never silently evicts the serving model.
    """
    if not models or not steps:
        raise ValueError("At least one model and one step are required")
    if len(deadline_forecasts) != len(steps):
        raise ValueError("deadline_forecasts must match workload steps")
    if not isinstance(load_delay_steps, int) or load_delay_steps < 0:
        raise ValueError("load_delay_steps must be a nonnegative integer")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    by_name = {m.name: m for m in models}
    if any(m.memory_gib > config.gpu_memory_gib for m in models):
        raise ValueError("Every model must fit on an individual GPU")
    known = set(names)
    for step, forecast in zip(steps, deadline_forecasts):
        if set(step.demand) - known or set(forecast) - known:
            raise ValueError("Unknown model in demand or deadline forecast")
        if any(not isfinite(v) or v < 0 for v in forecast.values()):
            raise ValueError("Deadline forecasts must be nonnegative and finite")

    active = [[] for _ in range(config.gpu_count)]
    pending_target = None
    pending_ready = None
    rows = []

    def capacity(placement):
        result = {n: 0.0 for n in names}
        for gpu in placement:
            for name in gpu:
                result[name] += by_name[name].compute_per_replica
        return result

    for index, step in enumerate(steps):
        event = "none"
        cancelled = False
        fulfilled = False
        reservation_memory = [0.0] * config.gpu_count

        # A reservation that reaches its deadline becomes the active placement.
        if pending_target is not None and pending_ready <= index:
            active = pending_target
            pending_target = None
            pending_ready = None
            event = "reservation_fulfilled"
            fulfilled = True

        # Refresh an outstanding reservation with the newly issued forecast.
        if pending_target is not None:
            desired = _pack(models, deadline_forecasts[index], config)
            refreshed = _deadline_target(models, desired, active, config, by_name)
            if refreshed is None or refreshed != pending_target:
                pending_target = None
                pending_ready = None
                cancelled = True
                event = "reservation_cancelled"

        actual = {n: step.demand.get(n, 0.0) for n in names}
        serving_placement = [list(gpu) for gpu in active]
        serving_capacity = capacity(active)
        served = {n: min(actual[n], serving_capacity[n]) for n in names}
        shortfall = {n: actual[n] - served[n] for n in names}

        if pending_target is not None:
            # _reservation_memory returns active + additions; the row-level
            # reservation field must contain additions only because active
            # memory is added separately in the transient-capacity guard.
            occupied = _memory(active, by_name)
            total_reserved_state = _reservation_memory(active, pending_target, by_name)
            reservation_memory = [
                total_reserved_state[i] - occupied[i]
                for i in range(config.gpu_count)
            ]

        requested = None
        reservation_accepted = False
        if pending_target is None:
            desired = _pack(models, deadline_forecasts[index], config)
            target = _deadline_target(models, desired, active, config, by_name)
            if target is None:
                event = "reservation_rejected_memory"
            elif target != active:
                transient = _reservation_memory(active, target, by_name)
                if all(v <= config.gpu_memory_gib + 1e-9 for v in transient):
                    pending_target = target
                    pending_ready = index + load_delay_steps + 1
                    reservation_memory = [
                        transient[i] - _memory(active, by_name)[i]
                        for i in range(config.gpu_count)
                    ]
                    requested = [list(gpu) for gpu in target]
                    reservation_accepted = True
                    event = "reservation_created"
                else:
                    event = "reservation_rejected_memory"

        transient = [
            _memory(active, by_name)[i] + reservation_memory[i]
            for i in range(config.gpu_count)
        ]
        if any(v > config.gpu_memory_gib + 1e-9 for v in transient):
            raise AssertionError("Active plus reserved memory exceeds GPU capacity")
        rows.append({
            "step": index,
            "policy": "deadline_aware_reservation",
            "load_delay_steps": load_delay_steps,
            "forecast_horizon_steps": load_delay_steps + 1,
            "serving_placement": serving_placement,
            "requested_placement": requested,
            "pending_ready_step": pending_ready,
            "event": event,
            "reservation_created": reservation_accepted,
            "reservation_rejected": event == "reservation_rejected_memory",
            "reservation_cancelled": cancelled,
            "reservation_fulfilled": fulfilled,
            "reservation_active": pending_target is not None,
            "reserved_memory_gib_by_gpu": reservation_memory,
            "transient_memory_gib_by_gpu": transient,
            "peak_transient_memory_gib": max(transient, default=0.0),
            "serving_gpu_steps": sum(bool(g) for g in serving_placement),
            "resident_replica_steps": sum(len(g) for g in serving_placement),
            "demand_by_model": actual,
            "served_by_model": served,
            "shortfall_by_model": shortfall,
            "total_demand": sum(actual.values()),
            "total_served": sum(served.values()),
            "total_shortfall": sum(shortfall.values()),
        })
    return rows


def summarize_deadline_reservations(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty reservation replay")
    demand = sum(r["total_demand"] for r in rows)
    served = sum(r["total_served"] for r in rows)
    shortfall = sum(r["total_shortfall"] for r in rows)
    if abs(demand - served - shortfall) > 1e-8:
        raise AssertionError("Demand accounting mismatch")
    return {
        "policy": "deadline_aware_reservation",
        "steps": len(rows),
        "total_demand": demand,
        "total_served": served,
        "total_shortfall": shortfall,
        "served_fraction": served / demand if demand else 1.0,
        "service_gap_steps": sum(r["total_demand"] > 0 and r["total_served"] == 0 for r in rows),
        "reservation_created": sum(r["reservation_created"] for r in rows),
        "reservation_rejected": sum(r.get("reservation_rejected", False) for r in rows),
        "reservation_cancelled": sum(r["reservation_cancelled"] for r in rows),
        "reservation_fulfilled": sum(r["reservation_fulfilled"] for r in rows),
        "reservation_active_steps": sum(r["reservation_active"] for r in rows),
        "reserved_memory_gib_steps": sum(sum(r["reserved_memory_gib_by_gpu"]) for r in rows),
        "peak_transient_memory_gib": max(r["peak_transient_memory_gib"] for r in rows),
        "serving_gpu_steps": sum(r["serving_gpu_steps"] for r in rows),
        "resident_replica_steps": sum(r["resident_replica_steps"] for r in rows),
        "forecast_horizon_steps": rows[0]["forecast_horizon_steps"],
    }
