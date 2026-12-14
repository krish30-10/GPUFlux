"""Evaluation helpers for assumption-labelled GPU capacity proxy replay."""
from __future__ import annotations

import math

import pandas as pd

from .policies import Forecast, Observation, PolicyConfig, replay_policy


def evaluate_policy_replay(
    observed: pd.DataFrame,
    forecasts: pd.DataFrame,
    config: PolicyConfig,
    *,
    time_col: str = "time_s",
    sm_col: str = "mean_sm_util",
    prediction_col: str = "prediction",
    issued_col: str = "issued_time_s",
    target_col: str = "time_s",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare policies on identical observed timestamps.

    Forecast rows must identify the issue timestamp explicitly. For every
    evaluated step after the first, a forecast must have been issued no later
    than the preceding observation. No actual request metrics are inferred.

    Returns (per_step, summary). All capacity and pressure metrics are
    *counterfactual proxies* based on fixed observed compute pressure.
    """
    for col in (time_col, sm_col):
        if col not in observed:
            raise ValueError(f"Observed data missing {col}")
    for col in (target_col, issued_col, prediction_col):
        if col not in forecasts:
            raise ValueError(f"Forecast data missing {col}")
    if observed.empty:
        raise ValueError("Observed data is empty")
    if observed[time_col].isna().any() or observed[sm_col].isna().any():
        raise ValueError("Observed time and SM must be complete")
    if observed[time_col].duplicated().any():
        raise ValueError("Duplicate observed timestamps")
    if forecasts[target_col].duplicated().any():
        raise ValueError("Duplicate forecast targets")

    obs = [
        Observation(float(t), float(sm))
        for t, sm in observed.sort_values(time_col)[[time_col, sm_col]].itertuples(index=False, name=None)
    ]
    fs = [
        Forecast(float(t), float(issue), float(pred))
        for t, issue, pred in forecasts[[target_col, issued_col, prediction_col]].itertuples(index=False, name=None)
    ]
    all_rows = []
    for name in ("static", "reactive", "predictive"):
        all_rows.extend(replay_policy(
            obs, config, policy=name,
            forecasts=fs if name == "predictive" else None,
        ))
    detail = pd.DataFrame(all_rows)
    cadence_h = ((obs[1].time_s - obs[0].time_s) / 3600.0) if len(obs) > 1 else math.nan
    summary = []
    for policy, group in detail.groupby("policy", sort=True):
        capacity = float(group["allocated_gpus"].sum())
        summary.append({
            "policy": policy,
            "steps": len(group),
            "mean_allocated_gpus_proxy": float(group["allocated_gpus"].mean()),
            "allocated_gpu_hours_proxy": capacity * cadence_h,
            "steps_above_target_proxy": int(group["above_target_proxy"].sum()),
            "steps_above_physical_capacity_proxy": int(group["above_physical_capacity_proxy"].sum()),
            "completed_scaling_events": int((group["event"] == "scale_completed").sum()),
        })
    result = pd.DataFrame(summary)
    static_capacity = result.loc[result["policy"] == "static", "allocated_gpu_hours_proxy"].iloc[0]
    result["capacity_time_change_vs_static_pct"] = (
        100 * (result["allocated_gpu_hours_proxy"] / static_capacity - 1)
        if math.isfinite(static_capacity) and static_capacity > 0 else math.nan
    )
    return detail, result
