"""Forecast calibration and safety-margin sensitivity for migration-aware placement.

Synthetic stress test deliberately places demand near a replica threshold so
forecast bias can change integer replica decisions. Not production evidence.
"""
from __future__ import annotations

from math import isfinite
from typing import Sequence

from .migration_placement import (
    simulate_migration_placement, summarize_migration_placement,
)
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def build_threshold_workload(
    *, steps: int = 36, burst_length: int = 6,
    forecast_factor: float = 1.0, demand_level: float = 5.0,
) -> list[MultiModelStep]:
    """Alternate model bursts with demand deliberately near replica thresholds."""
    if not isinstance(steps, int) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    if not isinstance(burst_length, int) or burst_length < 1:
        raise ValueError("burst_length must be a positive integer")
    if not isfinite(forecast_factor) or forecast_factor < 0:
        raise ValueError("forecast_factor must be nonnegative and finite")
    if not isfinite(demand_level) or demand_level <= 0:
        raise ValueError("demand_level must be positive and finite")
    demand = []
    for i in range(steps + 1):
        active = "chat" if (i // burst_length) % 2 == 0 else "embed"
        demand.append({
            "chat": demand_level if active == "chat" else 0.0,
            "embed": demand_level if active == "embed" else 0.0,
        })
    return [
        MultiModelStep(
            demand[i],
            {name: value * forecast_factor
             for name, value in demand[i + 1].items()},
        )
        for i in range(steps)
    ]


def apply_forecast_margin(
    steps: Sequence[MultiModelStep], margin: float
) -> list[MultiModelStep]:
    """Apply a nonnegative multiplicative safety margin to issued forecasts."""
    if not isfinite(margin) or margin < 0:
        raise ValueError("margin must be nonnegative and finite")
    return [
        MultiModelStep(
            step.demand,
            {name: value * (1.0 + margin)
             for name, value in (step.forecast_next or {}).items()},
        )
        for step in steps
    ]


def evaluate_forecast_margin_sensitivity(
    models: Sequence[ModelSpec],
    config: PlacementConfig,
    *,
    forecast_scenarios: dict[str, float] | None = None,
    margins: Sequence[float] = (0.0, 0.10, 0.25, 0.50),
    delays: Sequence[int] = (0, 1, 2),
    steps: int = 36,
    burst_length: int = 6,
    demand_level: float = 5.0,
) -> list[dict]:
    """Compare raw and margin-adjusted predictive placement across forecast bias."""
    scenarios = forecast_scenarios or {
        "perfect": 1.0,
        "underforecast_25pct": 0.75,
        "overforecast_25pct": 1.25,
    }
    if not scenarios or any(
        not name or not isfinite(factor) or factor < 0
        for name, factor in scenarios.items()
    ):
        raise ValueError("Forecast scenarios require names and finite nonnegative factors")
    if not margins or any(not isfinite(m) or m < 0 for m in margins):
        raise ValueError("Margins must be finite and nonnegative")
    if not delays or any(not isinstance(d, int) or d < 0 for d in delays):
        raise ValueError("Delays must be nonnegative integers")

    output = []
    compute = {model.name: model.compute_per_replica for model in models}
    for scenario, factor in scenarios.items():
        base = build_threshold_workload(
            steps=steps, burst_length=burst_length,
            forecast_factor=factor, demand_level=demand_level,
        )
        for delay in delays:
            for margin in margins:
                adjusted = apply_forecast_margin(base, margin)
                rows = simulate_migration_placement(
                    models, adjusted, config, policy="predictive",
                    load_delay_steps=delay,
                )
                summary = summarize_migration_placement(rows)
                allocated_compute = sum(
                    sum(compute[name] for gpu in row["serving_placement"] for name in gpu)
                    for row in rows
                )
                served = summary["total_served"]
                summary.update({
                    "forecast_scenario": scenario,
                    "forecast_factor": factor,
                    "safety_margin": margin,
                    "load_delay_steps": delay,
                    "policy": "predictive_margin",
                    "allocated_compute_steps": allocated_compute,
                    "unused_compute_steps": max(0.0, allocated_compute - served),
                    "service_gap_steps": sum(
                        r["total_demand"] > 0 and r["total_served"] == 0
                        for r in rows
                    ),
                    "partial_service_steps": sum(
                        0 < r["total_served"] < r["total_demand"] for r in rows
                    ),
                })
                output.append(summary)
    return output
