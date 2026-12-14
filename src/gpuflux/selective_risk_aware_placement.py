"""Selective risk review for migration-aware predictive placement.

The gate uses an ex-ante disagreement proxy between current observed synthetic
model demand and the issued next-step forecast. It is not a forecast-error
measurement (the next-step outcome is not yet observed), nor a production risk
classifier. The migration simulator retains memory and transition accounting.
"""
from __future__ import annotations

from typing import Sequence

from .migration_placement import simulate_migration_placement, summarize_migration_placement
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def forecast_disagreement_score(step: MultiModelStep, model_names: Sequence[str]) -> float:
    """Return normalized L1 disagreement: sum(abs(forecast-current))/max(sum(current), 1)."""
    current = {name: step.demand.get(name, 0.0) for name in model_names}
    forecast = {name: (step.forecast_next or {}).get(name, current[name]) for name in model_names}
    denominator = max(sum(current.values()), 1.0)
    return sum(abs(forecast[name] - current[name]) for name in model_names) / denominator


def build_selective_review_flags(
    steps: Sequence[MultiModelStep],
    model_names: Sequence[str],
    *,
    review_threshold: float,
) -> tuple[list[bool], list[float]]:
    """Flag only steps whose ex-ante forecast/current-demand disagreement crosses threshold."""
    if not steps:
        raise ValueError("at least one workload step is required")
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("model_names must be nonempty and unique")
    if review_threshold < 0:
        raise ValueError("review_threshold must be nonnegative")
    scores = [forecast_disagreement_score(step, model_names) for step in steps]
    return [score >= review_threshold for score in scores], scores


def simulate_selective_risk_aware_placement(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    config: PlacementConfig,
    *,
    review_threshold: float,
    load_delay_steps: int = 1,
) -> list[dict]:
    """Use forecast sizing on reviewed steps and current-demand sizing otherwise."""
    flags, scores = build_selective_review_flags(
        steps, [model.name for model in models], review_threshold=review_threshold
    )
    gated = [
        MultiModelStep(
            demand=dict(step.demand),
            forecast_next=dict(step.forecast_next or {}) if flag else dict(step.demand),
        )
        for step, flag in zip(steps, flags)
    ]
    rows = simulate_migration_placement(
        models, gated, config, policy="predictive", load_delay_steps=load_delay_steps
    )
    for row, flag, score in zip(rows, flags, scores):
        row["policy"] = "selective_risk_aware"
        row["risk_review_active"] = flag
        row["placement_basis"] = "forecast" if flag else "current_demand"
        row["forecast_disagreement_score"] = score
        row["review_threshold"] = review_threshold
    return rows


def summarize_selective_risk_aware_placement(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty selective risk-aware replay")
    summary = summarize_migration_placement(rows)
    flags = [bool(row["risk_review_active"]) for row in rows]
    summary.update({
        "policy": "selective_risk_aware",
        "risk_review_steps": sum(flags),
        "reactive_fallback_steps": len(flags) - sum(flags),
        "forecast_enabled_fraction": sum(flags) / len(flags),
        "mean_forecast_disagreement_score": sum(
            row["forecast_disagreement_score"] for row in rows
        ) / len(rows),
        "review_threshold": rows[0]["review_threshold"],
    })
    return summary
