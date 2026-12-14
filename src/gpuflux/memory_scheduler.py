"""Deterministic, assumption-explicit GPU memory and compute scheduling simulator.

Synthetic application demand and model residency; no production SLO claims.
One time step represents one configured observation interval.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal, Sequence


@dataclass(frozen=True)
class SchedulerConfig:
    gpu_count: int
    gpu_memory_gib: float
    model_memory_gib: float
    compute_per_gpu: float = 1.0
    provision_delay_steps: int = 1
    model_load_delay_steps: int = 1
    min_active_gpus: int = 1

    def __post_init__(self):
        if not (isinstance(self.gpu_count, int) and self.gpu_count >= 1):
            raise ValueError("gpu_count must be a positive integer")
        if not (isinstance(self.min_active_gpus, int) and 1 <= self.min_active_gpus <= self.gpu_count):
            raise ValueError("Invalid min_active_gpus")
        if any(not isfinite(x) or x <= 0 for x in (
            self.gpu_memory_gib, self.model_memory_gib, self.compute_per_gpu
        )):
            raise ValueError("Capacities and model size must be positive finite")
        if self.model_memory_gib > self.gpu_memory_gib:
            raise ValueError("Model cannot fit on one GPU")
        if any(not isinstance(x, int) or x < 0 for x in (
            self.provision_delay_steps, self.model_load_delay_steps
        )):
            raise ValueError("Delays must be nonnegative integers")


@dataclass(frozen=True)
class DemandStep:
    demand: float
    forecast_next: float | None = None

    def __post_init__(self):
        if not isfinite(self.demand) or self.demand < 0:
            raise ValueError("Demand must be nonnegative finite")
        if self.forecast_next is not None and (
            not isfinite(self.forecast_next) or self.forecast_next < 0
        ):
            raise ValueError("Forecast must be nonnegative finite")


def simulate(
    steps: Sequence[DemandStep],
    cfg: SchedulerConfig,
    *,
    policy: Literal["static", "reactive", "predictive", "memory_aware_predictive"],
) -> list[dict]:
    """Replay a single replicated model with one model replica per active GPU.

    Demand is a synthetic compute-equivalent quantity, not inferred SLO demand.
    Forecast_next at step t is assumed issued and available at the end of t,
    and predicts step t+1. Scaling requests occur after serving current demand.
    Provisioning and model loading take sequential delays; both must finish
    before a replica serves. One pending change at a time. All policies obey
    identical physical memory limits and delays.

    Predictive policy deliberately ignores model-load latency when sizing its
    lookahead, while memory-aware predictive explicitly accounts for total
    startup latency. This is a testable policy distinction, not a guarantee.
    """
    if policy not in {"static", "reactive", "predictive", "memory_aware_predictive"}:
        raise ValueError("Unknown policy")
    if not steps:
        raise ValueError("At least one demand step is required")
    active = cfg.gpu_count if policy == "static" else cfg.min_active_gpus
    pending = None  # (ready_step, target)
    rows = []
    startup = cfg.provision_delay_steps + cfg.model_load_delay_steps

    def desired(demand):
        return max(cfg.min_active_gpus, min(cfg.gpu_count,
                   ceil(demand / cfg.compute_per_gpu - 1e-12)))

    for i, step in enumerate(steps):
        event = "none"
        if pending is not None and pending[0] <= i:
            active = pending[1]
            pending = None
            event = "change_ready"
        capacity = active * cfg.compute_per_gpu
        served = min(step.demand, capacity)
        shortfall = max(0.0, step.demand - served)
        requested = active

        if policy != "static" and pending is None:
            if policy == "reactive":
                # A reactive controller can act only on demand just observed.
                target = desired(step.demand)
            elif policy == "predictive":
                target = desired(step.forecast_next if step.forecast_next is not None
                                 else step.demand)
            else:
                # Memory-aware lookahead: no future forecasts are fabricated.
                # Only use the available next-step forecast; account for load
                # latency by maintaining current capacity when a change would
                # not become ready by the predicted step.
                next_demand = step.forecast_next if step.forecast_next is not None else step.demand
                target = desired(next_demand)
                if startup > 1 and target < active:
                    target = active  # avoid speculative downscale with long reload
            requested = target
            if target != active:
                ready = i + 1 + startup
                if startup == 0:
                    active = target
                    event = "change_ready_after_service"
                else:
                    pending = (ready, target)
                    event = "change_requested"

        rows.append({
            "step": i, "policy": policy,
            "demand_compute_units": step.demand,
            "served_compute_units": served,
            "shortfall_compute_units": shortfall,
            "active_gpus": active if event != "change_ready_after_service" else requested,
            "serving_gpus": int(capacity / cfg.compute_per_gpu),
            "resident_model_memory_gib": int(capacity / cfg.compute_per_gpu) * cfg.model_memory_gib,
            "requested_gpus": requested,
            "pending_ready_step": pending[0] if pending else None,
            "event": event,
        })
    return rows
