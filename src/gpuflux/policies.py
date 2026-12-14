"""Deterministic, assumption-explicit GPU allocation policy replay.

This is a counterfactual capacity proxy, not an inference serving simulator.
No request latency, throughput, SLO or actual savings are estimated.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal, Sequence


@dataclass(frozen=True)
class PolicyConfig:
    min_gpus: int
    max_gpus: int
    reference_gpus: int
    target_sm_fraction: float = 0.65
    scale_up_delay_steps: int = 1
    scale_down_delay_steps: int = 1
    cooldown_steps: int = 1
    memory_floor_gpus: int | None = None

    def __post_init__(self) -> None:
        if not (1 <= self.min_gpus <= self.reference_gpus <= self.max_gpus):
            raise ValueError("Require 1 <= min_gpus <= reference_gpus <= max_gpus")
        if not (0 < self.target_sm_fraction <= 1):
            raise ValueError("target_sm_fraction must be in (0, 1]")
        if any(v < 0 for v in (
            self.scale_up_delay_steps, self.scale_down_delay_steps,
            self.cooldown_steps,
        )):
            raise ValueError("Delays and cooldown must be nonnegative")
        if self.memory_floor_gpus is not None and not (
            self.min_gpus <= self.memory_floor_gpus <= self.max_gpus
        ):
            raise ValueError("memory_floor_gpus must be within allocation bounds")


@dataclass(frozen=True)
class Observation:
    time_s: float
    sm_util_percent: float

    def __post_init__(self) -> None:
        if not (isfinite(self.time_s) and isfinite(self.sm_util_percent)):
            raise ValueError("Observation values must be finite")
        if not 0 <= self.sm_util_percent <= 100:
            raise ValueError("SM utilisation must be between 0 and 100")


@dataclass(frozen=True)
class Forecast:
    """Forecast for one observation, issued strictly before its timestamp."""
    target_time_s: float
    issued_time_s: float
    sm_util_percent: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (
            self.target_time_s, self.issued_time_s, self.sm_util_percent,
        )):
            raise ValueError("Forecast values must be finite")
        if self.issued_time_s >= self.target_time_s:
            raise ValueError("Forecast must be issued before target time")
        if not 0 <= self.sm_util_percent <= 100:
            raise ValueError("Forecast SM utilisation must be in [0, 100]")


def _required_gpus(sm_util_percent: float, cfg: PolicyConfig) -> int:
    # Reference-allocation compute-pressure proxy, NOT identified true demand.
    proxy_gpu_equivalents = cfg.reference_gpus * sm_util_percent / 100.0
    desired = ceil((proxy_gpu_equivalents / cfg.target_sm_fraction) - 1e-10)
    floor = max(cfg.min_gpus, cfg.memory_floor_gpus or cfg.min_gpus)
    return min(cfg.max_gpus, max(floor, desired))


def replay_policy(
    observations: Sequence[Observation],
    cfg: PolicyConfig,
    *,
    policy: Literal["static", "reactive", "predictive"],
    forecasts: Sequence[Forecast] | None = None,
) -> list[dict]:
    """Replay fixed-cadence observations using explicitly hypothetical capacity.

    Reactive decisions use the *previous* completed observation; predictive
    decisions use forecasts issued no later than that previous observation.
    Changes complete after the configured number of steps, and cooldown
    starts at completion. Pending changes are not replaced.
    """
    if policy not in {"static", "reactive", "predictive"}:
        raise ValueError("Unknown policy")
    if not observations:
        raise ValueError("At least one observation is required")
    times = [o.time_s for o in observations]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Observations must be strictly chronological")
    if len(times) > 2:
        cadence = times[1] - times[0]
        if any(abs((b - a) - cadence) > 1e-6 for a, b in zip(times, times[1:])):
            raise ValueError("Replay requires fixed cadence; resample explicitly")

    forecast_by_time: dict[float, Forecast] = {}
    if policy == "predictive":
        if forecasts is None:
            raise ValueError("Predictive policy requires forecasts")
        for f in forecasts:
            if f.target_time_s in forecast_by_time:
                raise ValueError("Duplicate forecast target")
            forecast_by_time[f.target_time_s] = f

    allocated = cfg.reference_gpus
    pending: tuple[int, int] | None = None  # (completion index, target)
    next_decision_step = 0
    rows: list[dict] = []

    for i, obs in enumerate(observations):
        event = "none"
        if pending is not None and pending[0] <= i:
            allocated = pending[1]
            pending = None
            next_decision_step = i + cfg.cooldown_steps + 1
            event = "scale_completed"

        requested = allocated
        if policy != "static" and i > 0 and pending is None and i >= next_decision_step:
            if policy == "reactive":
                pressure = observations[i - 1].sm_util_percent
            else:
                f = forecast_by_time.get(obs.time_s)
                if f is None:
                    raise ValueError(f"Missing forecast for {obs.time_s}")
                if f.issued_time_s > observations[i - 1].time_s:
                    raise ValueError("Forecast unavailable at decision time")
                pressure = f.sm_util_percent
            requested = _required_gpus(pressure, cfg)
            if requested != allocated:
                delay = (cfg.scale_up_delay_steps if requested > allocated
                         else cfg.scale_down_delay_steps)
                if delay == 0:
                    allocated = requested
                    next_decision_step = i + cfg.cooldown_steps + 1
                    event = "scale_completed"
                else:
                    pending = (i + delay, requested)
                    event = "scale_requested"

        # Hypothetical demand proxy held constant under the observed allocation.
        proxy = cfg.reference_gpus * obs.sm_util_percent / 100.0
        proxy_util = (100.0 * proxy / allocated)
        rows.append({
            "time_s": obs.time_s,
            "policy": policy,
            "allocated_gpus": allocated,
            "requested_gpus": requested,
            "compute_pressure_gpu_equivalents": proxy,
            "counterfactual_sm_proxy_percent": proxy_util,
            "above_target_proxy": proxy_util > 100.0 * cfg.target_sm_fraction,
            "above_physical_capacity_proxy": proxy_util > 100.0,
            "event": event,
        })
    return rows
