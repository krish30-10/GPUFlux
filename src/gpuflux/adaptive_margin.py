"""Calibration-selected forecast safety margins with untouched test scenarios.

This is a controlled simulator experiment, not production evidence. Margin
selection consumes calibration scenarios only; test scenarios are evaluated
only after the selected margin is frozen.
"""
from __future__ import annotations

from math import isfinite
from typing import Sequence

from .forecast_margin import evaluate_forecast_margin_sensitivity
from .multi_model_placement import ModelSpec, PlacementConfig


def select_safety_margin(
    calibration_rows: Sequence[dict],
    candidate_margins: Sequence[float],
    *,
    minimum_served_fraction: float = 0.95,
) -> dict:
    """Choose the smallest candidate meeting service target in every calibration case.

    Only zero-load-delay calibration rows are used for selection so the
    calibration objective is explicit and does not tune to test latency.
    If no candidate is feasible, choose the candidate with the highest
    worst-case served fraction, breaking ties toward the smaller margin.
    """
    if not calibration_rows:
        raise ValueError("calibration_rows must not be empty")
    if not candidate_margins:
        raise ValueError("candidate_margins must not be empty")
    if not isfinite(minimum_served_fraction) or not 0 < minimum_served_fraction <= 1:
        raise ValueError("minimum_served_fraction must be in (0, 1]")
    margins = sorted(set(float(m) for m in candidate_margins))
    if any(not isfinite(m) or m < 0 for m in margins):
        raise ValueError("candidate margins must be finite and nonnegative")
    calibration = [
        row for row in calibration_rows
        if row.get("load_delay_steps") == 0
    ]
    if not calibration:
        raise ValueError("calibration requires at least one zero-delay row")
    observed = {float(row["safety_margin"]) for row in calibration}
    if not set(margins).issubset(observed):
        raise ValueError("calibration results do not cover every candidate margin")
    worst = {
        margin: min(
            float(row["served_fraction"])
            for row in calibration
            if float(row["safety_margin"]) == margin
        )
        for margin in margins
    }
    feasible = [m for m in margins if worst[m] >= minimum_served_fraction]
    selected = min(feasible) if feasible else min(
        margins, key=lambda m: (-worst[m], m)
    )
    return {
        "selected_margin": selected,
        "calibration_worst_case_served_fraction": worst[selected],
        "minimum_served_fraction": minimum_served_fraction,
        "calibration_feasible": bool(feasible),
        "calibration_scenarios": sorted({
            str(row["forecast_scenario"]) for row in calibration
        }),
        "candidate_count": len(margins),
    }


def evaluate_validation_selected_margin(
    models: Sequence[ModelSpec],
    config: PlacementConfig,
    *,
    calibration_scenarios: dict[str, float],
    test_scenarios: dict[str, float],
    candidate_margins: Sequence[float] = (0.0, 0.10, 0.25, 0.50),
    fixed_margins: Sequence[float] = (0.0, 0.10, 0.25, 0.50),
    minimum_served_fraction: float = 0.95,
    delays: Sequence[int] = (0, 1, 2),
    steps: int = 36,
    burst_length: int = 6,
    demand_level: float = 5.0,
) -> tuple[dict, list[dict], list[dict]]:
    """Select on calibration scenarios, then compare frozen policy on test scenarios."""
    if not calibration_scenarios or not test_scenarios:
        raise ValueError("calibration and test scenarios must both be nonempty")
    overlap = set(calibration_scenarios) & set(test_scenarios)
    if overlap:
        raise ValueError(f"Scenario names must be disjoint: {sorted(overlap)}")
    calibration_rows = evaluate_forecast_margin_sensitivity(
        models, config, forecast_scenarios=calibration_scenarios,
        margins=candidate_margins, delays=(0,), steps=steps,
        burst_length=burst_length, demand_level=demand_level,
    )
    selection = select_safety_margin(
        calibration_rows, candidate_margins,
        minimum_served_fraction=minimum_served_fraction,
    )
    selected = float(selection["selected_margin"])
    comparison_margins = sorted(set(float(m) for m in fixed_margins) | {selected})
    test_rows = evaluate_forecast_margin_sensitivity(
        models, config, forecast_scenarios=test_scenarios,
        margins=comparison_margins, delays=delays, steps=steps,
        burst_length=burst_length, demand_level=demand_level,
    )
    for row in test_rows:
        margin = float(row["safety_margin"])
        row["evaluation_partition"] = "test"
        row["selected_margin"] = selected
        row["policy_label"] = (
            "validation_selected" if margin == selected
            else f"fixed_{margin:.2f}"
        )
    for row in calibration_rows:
        row["evaluation_partition"] = "calibration"
        row["selected_margin"] = selected
        row["policy_label"] = f"candidate_{float(row['safety_margin']):.2f}"
    return selection, calibration_rows, test_rows
