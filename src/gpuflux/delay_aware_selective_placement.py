"""Delay-aware selective risk placement with explicit lead-time forecasts.

This controller accepts forecasts issued now for the demand expected when a
migration can complete. The forecasts are synthetic inputs in the included
experiment; they are not reconstructed from future observations at runtime.
"""
from __future__ import annotations

from math import isfinite
from typing import Mapping, Sequence

from .migration_placement import (
    simulate_migration_placement,
    summarize_migration_placement,
)
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def lead_time_disagreement_score(
    current_demand: Mapping[str, float],
    lead_forecast: Mapping[str, float],
    model_names: Sequence[str],
    *,
    load_delay_steps: int,
) -> float:
    """Scale normalized L1 demand transition by the migration lead-time factor."""
    if not isinstance(load_delay_steps, int) or load_delay_steps < 0:
        raise ValueError("load_delay_steps must be a nonnegative integer")
    current_total = sum(current_demand.get(name, 0.0) for name in model_names)
    difference = sum(
        abs(lead_forecast.get(name, current_demand.get(name, 0.0))
            - current_demand.get(name, 0.0))
        for name in model_names
    )
    return difference / max(current_total, 1.0) * (load_delay_steps + 1)


def build_delay_aware_review_flags(
    steps: Sequence[MultiModelStep],
    lead_forecasts: Sequence[Mapping[str, float]],
    model_names: Sequence[str],
    *,
    load_delay_steps: int,
    review_threshold: float,
) -> tuple[list[bool], list[float]]:
    """Flag forecast transitions whose delay-weighted disagreement crosses gate."""
    if not steps:
        raise ValueError("at least one workload step is required")
    if len(lead_forecasts) != len(steps):
        raise ValueError("lead_forecasts must match the number of workload steps")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("model_names must be nonempty and unique")
    if not isfinite(review_threshold) or review_threshold < 0:
        raise ValueError("review_threshold must be nonnegative and finite")
    if not isinstance(load_delay_steps, int) or load_delay_steps < 0:
        raise ValueError("load_delay_steps must be a nonnegative integer")
    known = set(model_names)
    scores = []
    for step, forecast in zip(steps, lead_forecasts):
        if set(step.demand) - known or set(forecast) - known:
            raise ValueError("Step or lead forecast contains an unknown model")
        if any(not isfinite(value) or value < 0 for value in forecast.values()):
            raise ValueError("Lead forecasts must be nonnegative and finite")
        scores.append(lead_time_disagreement_score(
            step.demand, forecast, model_names,
            load_delay_steps=load_delay_steps,
        ))
    return [score >= review_threshold for score in scores], scores


def simulate_delay_aware_selective_placement(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    lead_forecasts: Sequence[Mapping[str, float]],
    config: PlacementConfig,
    *,
    review_threshold: float,
    load_delay_steps: int,
) -> list[dict]:
    """Stage a placement from lead-time forecasts only when risk gate is active.

    A forecast at step t is interpreted as the forecast issued at t for the
    demand expected at t + load_delay_steps + 1, matching the simulator's
    placement activation timing. When the gate is inactive, current demand is
    used. The caller is responsible for supplying genuinely issuance-time
    forecasts; future realized demand must never be passed to a live controller.
    """
    names = [model.name for model in models]
    flags, scores = build_delay_aware_review_flags(
        steps, lead_forecasts, names,
        load_delay_steps=load_delay_steps,
        review_threshold=review_threshold,
    )
    staged = [
        MultiModelStep(
            demand=dict(step.demand),
            forecast_next=(dict(forecast) if flag else dict(step.demand)),
        )
        for step, forecast, flag in zip(steps, lead_forecasts, flags)
    ]
    rows = simulate_migration_placement(
        models, staged, config, policy="predictive",
        load_delay_steps=load_delay_steps,
    )
    for row, flag, score in zip(rows, flags, scores):
        row.update({
            "policy": "delay_aware_selective",
            "risk_review_active": flag,
            "placement_basis": "lead_time_forecast" if flag else "current_demand",
            "lead_time_disagreement_score": score,
            "review_threshold": review_threshold,
            "forecast_horizon_steps": load_delay_steps + 1,
            "capacity_reservation_active": flag,
        })
    return rows


def summarize_delay_aware_selective_placement(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty delay-aware selective replay")
    summary = summarize_migration_placement(rows)
    flags = [bool(row["risk_review_active"]) for row in rows]
    summary.update({
        "policy": "delay_aware_selective",
        "risk_review_steps": sum(flags),
        "fallback_steps": len(flags) - sum(flags),
        "forecast_enabled_fraction": sum(flags) / len(flags),
        "mean_lead_time_disagreement_score": sum(
            row["lead_time_disagreement_score"] for row in rows
        ) / len(rows),
        "review_threshold": rows[0]["review_threshold"],
        "forecast_horizon_steps": rows[0]["forecast_horizon_steps"],
        "capacity_reservation_steps": sum(
            bool(row["capacity_reservation_active"]) for row in rows
        ),
        "service_gap_steps": sum(
            row["total_demand"] > 0 and row["total_served"] == 0 for row in rows
        ),
        "pending_demand_steps": sum(
            row["pending_ready_step"] is not None and row["total_demand"] > 0
            for row in rows
        ),
    })
    return summary
