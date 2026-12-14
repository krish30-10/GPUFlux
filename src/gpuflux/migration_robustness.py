"""Forecast-uncertainty and migration-delay robustness experiments.

Synthetic evaluation only; results are not production SLO or savings claims.
"""
from __future__ import annotations

from typing import Sequence

from .migration_placement import simulate_migration_placement, summarize_migration_placement
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def build_switching_workload(
    *, steps: int = 36, burst_length: int = 6, forecast_factor: float = 1.0
) -> list[MultiModelStep]:
    """Create alternating chat/embed bursts and issuance-time next-step forecasts."""
    if not isinstance(steps, int) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    if not isinstance(burst_length, int) or burst_length < 1:
        raise ValueError("burst_length must be a positive integer")
    if forecast_factor < 0:
        raise ValueError("forecast_factor must be nonnegative")
    demand = []
    for i in range(steps + 1):
        active = "chat" if (i // burst_length) % 2 == 0 else "embed"
        demand.append({"chat": 4.0 if active == "chat" else 0.0,
                       "embed": 4.0 if active == "embed" else 0.0})
    return [
        MultiModelStep(demand[i], {
            name: value * forecast_factor
            for name, value in demand[i + 1].items()
        })
        for i in range(steps)
    ]


def evaluate_migration_robustness(
    models: Sequence[ModelSpec],
    config: PlacementConfig,
    *,
    forecast_scenarios: dict[str, float] | None = None,
    delays: Sequence[int] = (0, 1, 2),
    steps: int = 36,
    burst_length: int = 6,
) -> list[dict]:
    """Compare reactive and predictive migration over forecast errors and delays."""
    scenarios = forecast_scenarios or {
        "perfect": 1.0, "underforecast_25pct": 0.75,
        "overforecast_25pct": 1.25,
    }
    if not scenarios or any(not name or factor < 0 for name, factor in scenarios.items()):
        raise ValueError("Forecast scenarios require names and nonnegative factors")
    if not delays or any(not isinstance(d, int) or d < 0 for d in delays):
        raise ValueError("Delays must be nonnegative integers")
    output = []
    for scenario, factor in scenarios.items():
        workload = build_switching_workload(
            steps=steps, burst_length=burst_length, forecast_factor=factor
        )
        for delay in delays:
            for policy in ("reactive", "predictive"):
                rows = simulate_migration_placement(
                    models, workload, config, policy=policy,
                    load_delay_steps=delay,
                )
                summary = summarize_migration_placement(rows)
                summary.update({
                    "forecast_scenario": scenario,
                    "forecast_factor": factor,
                    "load_delay_steps": delay,
                    "policy": policy,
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
