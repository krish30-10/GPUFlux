"""Risk-gated predictive placement over the migration-aware simulator.

A review flag permits the one-step demand forecast to influence placement.
Without a flag, placement sizing falls back to observed current demand. This
is a synthetic decision-policy interface: it does not map Alibaba GPU IDs to
model replicas, issue GPU-count commands, or establish production safety.
"""
from __future__ import annotations

from typing import Sequence

from .migration_placement import (
    simulate_migration_placement,
    summarize_migration_placement,
)
from .multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def simulate_risk_aware_placement(
    models: Sequence[ModelSpec],
    steps: Sequence[MultiModelStep],
    config: PlacementConfig,
    *,
    risk_review_flags: Sequence[bool],
    load_delay_steps: int = 1,
) -> list[dict]:
    """Use forecasts only on flagged steps; otherwise use current demand.

    The existing migration simulator supplies transient-memory accounting,
    make-before-break/break-before-make handling, and delayed activation.
    A true flag means "forecast review permits predictive sizing", not
    "scale down" or "memory-safe".
    """
    if len(risk_review_flags) != len(steps):
        raise ValueError("risk_review_flags must have exactly one value per step")
    if any(type(flag) is not bool for flag in risk_review_flags):
        raise ValueError("risk_review_flags must contain booleans")

    gated_steps = []
    for step, review in zip(steps, risk_review_flags):
        forecast = step.forecast_next if review else step.demand
        gated_steps.append(MultiModelStep(
            demand=dict(step.demand),
            forecast_next=dict(forecast or {}),
        ))

    rows = simulate_migration_placement(
        models, gated_steps, config, policy="predictive",
        load_delay_steps=load_delay_steps,
    )
    for row, review in zip(rows, risk_review_flags):
        row["policy"] = "risk_aware"
        row["risk_review_active"] = review
        row["placement_basis"] = "forecast" if review else "current_demand"
    return rows


def summarize_risk_aware_placement(
    rows: Sequence[dict], risk_review_flags: Sequence[bool] | None = None
) -> dict:
    """Summarize service, resource, migration, and review-gate activity."""
    if not rows:
        raise ValueError("Cannot summarize empty risk-aware replay")
    if risk_review_flags is not None and len(risk_review_flags) != len(rows):
        raise ValueError("risk_review_flags length must match rows")
    summary = summarize_migration_placement(rows)
    flags = [bool(row["risk_review_active"]) for row in rows]
    summary.update({
        "policy": "risk_aware",
        "risk_review_steps": sum(flags),
        "reactive_fallback_steps": len(flags) - sum(flags),
        "forecast_enabled_fraction": sum(flags) / len(flags),
    })
    return summary
