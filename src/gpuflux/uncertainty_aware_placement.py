"""Uncertainty-aware predictive placement with migration and memory guardrails.

This controller consumes issuance-time point forecasts plus per-model absolute
uncertainty estimates. It uses a one-sided upper forecast bound only when the
normalized uncertainty score is within a threshold; otherwise it sizes from
current observed demand. This is a synthetic research policy, not a production
uncertainty estimator or scheduler.
"""
from __future__ import annotations

from math import isfinite
from typing import Mapping, Sequence

from .migration_placement import (
    simulate_migration_placement,
    summarize_migration_placement,
)
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def normalized_uncertainty_score(
    step: MultiModelStep,
    uncertainty: Mapping[str, float],
    model_names: Sequence[str],
) -> float:
    """Return sum of absolute uncertainty widths / max(total forecast, 1)."""
    forecast = step.forecast_next or {}
    numerator = sum(uncertainty.get(name, 0.0) for name in model_names)
    denominator = max(sum(forecast.get(name, step.demand.get(name, 0.0))
                          for name in model_names), 1.0)
    return numerator / denominator


def simulate_uncertainty_aware_placement(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    uncertainty_by_step: Sequence[Mapping[str, float]],
    config: PlacementConfig,
    *,
    uncertainty_threshold: float,
    uncertainty_multiplier: float = 1.0,
    load_delay_steps: int = 1,
) -> list[dict]:
    """Replay an uncertainty-gated upper-bound forecast placement policy.

    At each step, if normalized uncertainty is <= threshold, placement sizing
    uses max(0, point_forecast + multiplier * absolute_uncertainty) per model.
    Otherwise it uses current observed demand as a conservative reactive
    fallback. The migration simulator enforces transient memory limits and
    explicit make-before-break / break-before-make transitions.
    """
    if not models or not steps:
        raise ValueError("At least one model and one step are required")
    if len(uncertainty_by_step) != len(steps):
        raise ValueError("uncertainty_by_step must match the number of steps")
    if not isfinite(uncertainty_threshold) or uncertainty_threshold < 0:
        raise ValueError("uncertainty_threshold must be nonnegative and finite")
    if not isfinite(uncertainty_multiplier) or uncertainty_multiplier < 0:
        raise ValueError("uncertainty_multiplier must be nonnegative and finite")
    names = [model.name for model in models]
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    known = set(names)
    prepared, scores, accepted = [], [], []
    for step, uncertainty in zip(steps, uncertainty_by_step):
        if set(uncertainty) - known:
            raise ValueError("Uncertainty supplied for an unknown model")
        if any(not isfinite(value) or value < 0 for value in uncertainty.values()):
            raise ValueError("Uncertainty values must be nonnegative and finite")
        score = normalized_uncertainty_score(step, uncertainty, names)
        use_forecast = score <= uncertainty_threshold
        point = step.forecast_next or {}
        sizing = (
            {name: max(0.0, point.get(name, step.demand.get(name, 0.0))
                       + uncertainty_multiplier * uncertainty.get(name, 0.0))
             for name in names}
            if use_forecast
            else {name: step.demand.get(name, 0.0) for name in names}
        )
        prepared.append(MultiModelStep(dict(step.demand), sizing))
        scores.append(score)
        accepted.append(use_forecast)

    rows = simulate_migration_placement(
        models, prepared, config, policy="predictive",
        load_delay_steps=load_delay_steps,
    )
    for row, score, use_forecast in zip(rows, scores, accepted):
        row.update({
            "policy": "uncertainty_aware",
            "normalized_uncertainty_score": score,
            "uncertainty_review_active": use_forecast,
            "placement_basis": "upper_forecast_bound" if use_forecast else "reactive_fallback",
            "uncertainty_threshold": uncertainty_threshold,
            "uncertainty_multiplier": uncertainty_multiplier,
        })
    return rows


def summarize_uncertainty_aware_placement(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize empty uncertainty-aware replay")
    summary = summarize_migration_placement(rows)
    accepted = [bool(row["uncertainty_review_active"]) for row in rows]
    summary.update({
        "policy": "uncertainty_aware",
        "forecast_bound_steps": sum(accepted),
        "reactive_fallback_steps": len(accepted) - sum(accepted),
        "forecast_bound_fraction": sum(accepted) / len(accepted),
        "mean_normalized_uncertainty": sum(
            row["normalized_uncertainty_score"] for row in rows
        ) / len(rows),
        "uncertainty_threshold": rows[0]["uncertainty_threshold"],
        "uncertainty_multiplier": rows[0]["uncertainty_multiplier"],
    })
    return summary
