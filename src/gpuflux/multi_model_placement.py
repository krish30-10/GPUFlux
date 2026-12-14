"""Synthetic multi-model GPU memory placement and compute-serving simulator.

This is a placement feasibility experiment, not a production scheduler or SLO model.
Each GPU can host multiple model replicas subject to aggregate memory capacity.
Placement is recomputed per step; this first version intentionally excludes load
latency, migration cost, queueing, and forecast uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ModelSpec:
    name: str
    memory_gib: float
    compute_per_replica: float

    def __post_init__(self):
        if not self.name:
            raise ValueError("Model name must be nonempty")
        if any(not isfinite(v) or v <= 0 for v in
               (self.memory_gib, self.compute_per_replica)):
            raise ValueError("Model memory and compute must be positive finite")


@dataclass(frozen=True)
class MultiModelStep:
    demand: Mapping[str, float]
    forecast_next: Mapping[str, float] | None = None

    def __post_init__(self):
        for values in (self.demand, self.forecast_next or {}):
            if any(not isfinite(v) or v < 0 for v in values.values()):
                raise ValueError("Demands and forecasts must be nonnegative finite")


@dataclass(frozen=True)
class PlacementConfig:
    gpu_count: int
    gpu_memory_gib: float

    def __post_init__(self):
        if not isinstance(self.gpu_count, int) or self.gpu_count < 1:
            raise ValueError("gpu_count must be a positive integer")
        if not isfinite(self.gpu_memory_gib) or self.gpu_memory_gib <= 0:
            raise ValueError("gpu_memory_gib must be positive finite")


def _pack(models: Sequence[ModelSpec], scores: Mapping[str, float],
          cfg: PlacementConfig) -> list[list[str]]:
    """Greedy demand-priority placement with best-fit remaining memory."""
    bins: list[list[str]] = [[] for _ in range(cfg.gpu_count)]
    remaining = [cfg.gpu_memory_gib] * cfg.gpu_count
    replicas = []
    for model in models:
        count = min(cfg.gpu_count, ceil(scores.get(model.name, 0.0) /
                                       model.compute_per_replica - 1e-12))
        replicas.extend([model] * count)
    replicas.sort(key=lambda m: (scores.get(m.name, 0.0) /
                                 m.compute_per_replica, m.memory_gib), reverse=True)
    for model in replicas:
        candidates = [i for i, free in enumerate(remaining)
                      if free + 1e-12 >= model.memory_gib]
        if not candidates:
            continue
        # Best fit reduces stranded memory; index breaks ties deterministically.
        idx = min(candidates, key=lambda i: (remaining[i] - model.memory_gib, i))
        bins[idx].append(model.name)
        remaining[idx] -= model.memory_gib
    return bins


def simulate_multi_model(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    config: PlacementConfig,
    *,
    policy: str,
) -> list[dict]:
    """Replay static, reactive, or one-step predictive multi-model placement.

    Static uses the maximum observed demand over the supplied replay as a
    clairvoyant capacity reference. Reactive uses current demand. Predictive
    uses only forecast_next supplied at the current step, falling back to
    current demand for missing model forecasts. The static reference is
    intentionally optimistic and must not be treated as deployable.
    """
    if policy not in {"static", "reactive", "predictive"}:
        raise ValueError("Unknown policy")
    if not models or not steps:
        raise ValueError("At least one model and one step are required")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    if any(m.memory_gib > config.gpu_memory_gib for m in models):
        raise ValueError("Every model must fit on an individual GPU")
    known = set(names)
    if any(set(s.demand) - known or set(s.forecast_next or {}) - known for s in steps):
        raise ValueError("Step contains demand for an unknown model")

    peak = {name: max(s.demand.get(name, 0.0) for s in steps) for name in names}
    rows = []
    for index, step in enumerate(steps):
        if policy == "static":
            scores = peak
        elif policy == "predictive":
            scores = {name: (step.forecast_next or {}).get(
                name, step.demand.get(name, 0.0)) for name in names}
        else:
            scores = {name: step.demand.get(name, 0.0) for name in names}
        placement = _pack(models, scores, config)
        served = {name: 0.0 for name in names}
        memory_used = [0.0] * config.gpu_count
        for gpu, residents in enumerate(placement):
            for name in residents:
                model = next(m for m in models if m.name == name)
                memory_used[gpu] += model.memory_gib
                served[name] += model.compute_per_replica
        actual = {name: step.demand.get(name, 0.0) for name in names}
        served = {name: min(actual[name], served[name]) for name in names}
        shortfall = {name: actual[name] - served[name] for name in names}
        rows.append({
            "step": index, "policy": policy, "placement": placement,
            "resident_replicas": sum(map(len, placement)),
            "gpu_steps": sum(bool(x) for x in placement),
            "memory_used_gib_by_gpu": memory_used,
            "max_memory_used_gib": max(memory_used, default=0.0),
            "demand_by_model": actual, "served_by_model": served,
            "shortfall_by_model": shortfall,
            "total_demand": sum(actual.values()),
            "total_served": sum(served.values()),
            "total_shortfall": sum(shortfall.values()),
        })
    return rows


def summarize_multi_model(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty placement replay")
    demand = sum(r["total_demand"] for r in rows)
    served = sum(r["total_served"] for r in rows)
    shortfall = sum(r["total_shortfall"] for r in rows)
    if abs(demand - served - shortfall) > 1e-8:
        raise AssertionError("Demand accounting mismatch")
    return {
        "steps": len(rows), "total_demand": demand, "total_served": served,
        "total_shortfall": shortfall,
        "served_fraction": served / demand if demand else 1.0,
        "gpu_steps": sum(r["gpu_steps"] for r in rows),
        "resident_replica_steps": sum(r["resident_replicas"] for r in rows),
        "peak_gpu_memory_gib": max(r["max_memory_used_gib"] for r in rows),
    }
