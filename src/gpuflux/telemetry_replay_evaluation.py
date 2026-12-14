"""Causal, trace-driven audit of one-hour-ahead GPU pressure signals.

This module evaluates decision-time information only. It does not infer
counterfactual GPU counts or request-level service outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_causal_telemetry_replay(
    aligned: pd.DataFrame,
    test_detail: pd.DataFrame,
    *,
    sm_pressure_threshold_pct: float = 15.0,
    memory_guardrail_pct: float = 95.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare reactive and calibrated predictive pressure signals on held-out hours.

    Reactive decisions use SM observed at forecast issue time. Predictive
    decisions use the validation-calibrated forecast issued at that same time.
    Target-hour telemetry is joined only to score the decision retrospectively.
    Memory guardrails also use issue-time memory, never target-time memory.
    """
    required_aligned = {
        "gpu_type", "time_s", "allocated_gpu", "mean_gpu_mem", "mean_sm_util"
    }
    required_test = {
        "gpu_type", "forecast_model", "target_time_s", "issued_time_s",
        "actual", "raw_prediction", "adjusted_prediction", "safety_margin",
    }
    if required_aligned - set(aligned.columns):
        raise ValueError(
            f"aligned missing columns: {sorted(required_aligned - set(aligned.columns))}"
        )
    if required_test - set(test_detail.columns):
        raise ValueError(
            f"test_detail missing columns: {sorted(required_test - set(test_detail.columns))}"
        )
    for name, value in (
        ("sm_pressure_threshold_pct", sm_pressure_threshold_pct),
        ("memory_guardrail_pct", memory_guardrail_pct),
    ):
        if not np.isfinite(value) or not 0 < value <= 100:
            raise ValueError(f"{name} must be finite and in (0, 100]")
    if aligned.empty or test_detail.empty:
        raise ValueError("aligned and test_detail must be nonempty")
    if aligned.duplicated(["gpu_type", "time_s"]).any():
        raise ValueError("aligned must have unique GPU/time rows")
    if test_detail.duplicated(
        ["gpu_type", "forecast_model", "target_time_s"]
    ).any():
        raise ValueError("test_detail must have unique GPU/model/target rows")

    resource_cols = [
        "gpu_type", "time_s", "allocated_gpu", "mean_gpu_mem", "mean_sm_util"
    ]
    issue = aligned[resource_cols].rename(columns={
        "time_s": "issued_time_s",
        "allocated_gpu": "issue_allocated_gpus",
        "mean_gpu_mem": "issue_memory_util_pct",
        "mean_sm_util": "issue_sm_util_pct",
    })
    target = aligned[resource_cols].rename(columns={
        "time_s": "target_time_s",
        "allocated_gpu": "target_observed_allocated_gpus",
        "mean_gpu_mem": "target_observed_memory_util_pct",
        "mean_sm_util": "target_observed_sm_util_pct",
    })
    rows = test_detail.merge(
        issue, on=["gpu_type", "issued_time_s"], how="left", validate="many_to_one"
    ).merge(
        target, on=["gpu_type", "target_time_s"], how="left", validate="many_to_one"
    )
    numeric = [
        "issue_allocated_gpus", "issue_memory_util_pct", "issue_sm_util_pct",
        "target_observed_allocated_gpus", "target_observed_memory_util_pct",
        "target_observed_sm_util_pct", "actual", "raw_prediction",
        "adjusted_prediction", "safety_margin",
    ]
    if rows[numeric].isna().any().any() or not np.isfinite(
        rows[numeric].to_numpy(dtype=float)
    ).all():
        raise ValueError("Every issue and target must match finite observed telemetry")
    for col in (
        "issue_memory_util_pct", "issue_sm_util_pct",
        "target_observed_memory_util_pct", "target_observed_sm_util_pct",
        "actual", "raw_prediction", "adjusted_prediction",
    ):
        if ((rows[col] < 0) | (rows[col] > 100)).any():
            raise ValueError(f"{col} must be in [0, 100]")
    if not (pd.to_numeric(rows.issued_time_s) < pd.to_numeric(rows.target_time_s)).all():
        raise ValueError("Issue time must precede target time")

    rows["actual_target_high_pressure"] = (
        rows.target_observed_sm_util_pct >= sm_pressure_threshold_pct
    )
    rows["reactive_high_pressure"] = (
        rows.issue_sm_util_pct >= sm_pressure_threshold_pct
    )
    rows["predictive_raw_high_pressure"] = (
        rows.raw_prediction >= sm_pressure_threshold_pct
    )
    rows["predictive_adjusted_high_pressure"] = (
        rows.adjusted_prediction >= sm_pressure_threshold_pct
    )
    rows["issue_memory_guardrail_triggered"] = (
        rows.issue_memory_util_pct >= memory_guardrail_pct
    )
    rows["target_memory_guardrail_observed"] = (
        rows.target_observed_memory_util_pct >= memory_guardrail_pct
    )
    rows["safe_scale_down_identifiable"] = False
    rows["allocation_action"] = "NO_GPU_COUNT_CHANGE_INFERRED"
    rows["decision_information_time_s"] = rows.issued_time_s
    rows["forecast_horizon_hours"] = (
        rows.target_time_s - rows.issued_time_s
    ) / 3600.0

    summaries = []
    signals = {
        "reactive": "reactive_high_pressure",
        "predictive_raw": "predictive_raw_high_pressure",
        "predictive_margin_adjusted": "predictive_adjusted_high_pressure",
    }
    for (gpu, model), group in rows.groupby(
        ["gpu_type", "forecast_model"], sort=True
    ):
        actual = group.actual_target_high_pressure.to_numpy(dtype=bool)
        for label, column in signals.items():
            predicted = group[column].to_numpy(dtype=bool)
            tp = int(np.sum(predicted & actual))
            fp = int(np.sum(predicted & ~actual))
            fn = int(np.sum(~predicted & actual))
            tn = int(np.sum(~predicted & ~actual))
            ordered = group.sort_values("target_time_s")[column].to_numpy(dtype=bool)
            summaries.append({
                "gpu_type": gpu,
                "forecast_model": model,
                "signal": label,
                "test_hours": len(group),
                "pressure_threshold_pct": sm_pressure_threshold_pct,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
                "alert_hours": int(predicted.sum()),
                "alert_transitions": int(np.sum(ordered[1:] != ordered[:-1])),
                "issue_memory_guardrail_hours": int(
                    group.issue_memory_guardrail_triggered.sum()
                ),
                "target_memory_guardrail_hours_observed": int(
                    group.target_memory_guardrail_observed.sum()
                ),
                "safe_scale_down_identifiable": False,
                "request_latency_or_slo_measured": False,
            })
    return (
        rows.sort_values(
            ["gpu_type", "forecast_model", "target_time_s"]
        ).reset_index(drop=True),
        pd.DataFrame(summaries),
    )
