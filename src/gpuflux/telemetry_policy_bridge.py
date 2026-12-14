"""Telemetry-to-policy advisory bridge with explicit evidence boundaries.

This module combines held-out SM forecasts, validation-calibrated margins,
and observed memory telemetry. It emits conservative review states, not GPU
allocation commands: aggregate telemetry cannot identify safe GPU removal or
request-level service effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_telemetry_policy_advisory(
    aligned: pd.DataFrame,
    test_detail: pd.DataFrame,
    *,
    sm_pressure_threshold_pct: float = 15.0,
    memory_guardrail_pct: float = 95.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join held-out forecasts to observed resource state and emit review flags.

    A high predicted SM value is a compute-pressure signal, not a request
    arrival-rate or SLO estimate. High memory utilisation triggers a hold
    guardrail. Even below that threshold, aggregate observations do not prove
    that GPU removal is memory-safe; safe_scale_down_identifiable is always
    False until controlled intervention data exist.
    """
    aligned_required = {
        "gpu_type", "time_s", "allocated_gpu", "mean_gpu_mem", "mean_sm_util"
    }
    detail_required = {
        "gpu_type", "forecast_model", "target_time_s", "issued_time_s",
        "actual", "raw_prediction", "adjusted_prediction", "safety_margin",
    }
    if aligned_required - set(aligned.columns):
        raise ValueError(f"aligned missing columns: {sorted(aligned_required - set(aligned.columns))}")
    if detail_required - set(test_detail.columns):
        raise ValueError(f"test_detail missing columns: {sorted(detail_required - set(test_detail.columns))}")
    if not np.isfinite(sm_pressure_threshold_pct) or not 0 < sm_pressure_threshold_pct <= 100:
        raise ValueError("sm_pressure_threshold_pct must be in (0, 100]")
    if not np.isfinite(memory_guardrail_pct) or not 0 < memory_guardrail_pct <= 100:
        raise ValueError("memory_guardrail_pct must be in (0, 100]")
    if aligned.duplicated(["gpu_type", "time_s"]).any():
        raise ValueError("aligned must have unique GPU/time rows")
    if test_detail.duplicated(["gpu_type", "forecast_model", "target_time_s"]).any():
        raise ValueError("test_detail must have unique GPU/model/target rows")
    if not (pd.to_numeric(test_detail.issued_time_s) < pd.to_numeric(test_detail.target_time_s)).all():
        raise ValueError("Forecast issue time must precede target time")

    resources = aligned[[
        "gpu_type", "time_s", "allocated_gpu", "mean_gpu_mem", "mean_sm_util"
    ]].rename(columns={
        "time_s": "target_time_s",
        "allocated_gpu": "observed_allocated_gpus",
        "mean_gpu_mem": "observed_memory_util_pct",
        "mean_sm_util": "observed_sm_util_pct",
    })
    rows = test_detail.merge(
        resources, on=["gpu_type", "target_time_s"], how="left", validate="many_to_one"
    )
    if rows[["observed_allocated_gpus", "observed_memory_util_pct", "observed_sm_util_pct"]].isna().any().any():
        raise ValueError("Every held-out forecast must match an observed resource row")
    numeric = [
        "observed_allocated_gpus", "observed_memory_util_pct",
        "observed_sm_util_pct", "actual", "raw_prediction", "adjusted_prediction",
    ]
    if not np.isfinite(rows[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Resource and forecast values must be finite")
    if ((rows.observed_memory_util_pct < 0) | (rows.observed_memory_util_pct > 100)).any():
        raise ValueError("Memory utilisation must be in [0, 100]")
    if ((rows.observed_sm_util_pct < 0) | (rows.observed_sm_util_pct > 100)).any():
        raise ValueError("SM utilisation must be in [0, 100]")

    rows["actual_high_compute_pressure"] = rows.observed_sm_util_pct >= sm_pressure_threshold_pct
    rows["raw_high_compute_pressure"] = rows.raw_prediction >= sm_pressure_threshold_pct
    rows["adjusted_high_compute_pressure"] = rows.adjusted_prediction >= sm_pressure_threshold_pct
    rows["memory_guardrail_triggered"] = rows.observed_memory_util_pct >= memory_guardrail_pct
    rows["safe_scale_down_identifiable"] = False
    rows["policy_action"] = np.where(
        rows.adjusted_high_compute_pressure,
        "HOLD_ALLOCATION_AND_REVIEW_COMPUTE_CAPACITY",
        "HOLD_CURRENT_ALLOCATION",
    )
    rows["memory_decision"] = np.where(
        rows.memory_guardrail_triggered,
        "HIGH_MEMORY_USE_BLOCKS_SCALE_DOWN",
        "HEADROOM_STILL_UNIDENTIFIED",
    )
    rows["allocation_interpretation"] = (
        "Observed allocation is context only; no GPU-count change is inferred"
    )

    summaries = []
    for (gpu, model), group in rows.groupby(["gpu_type", "forecast_model"], sort=True):
        actual = group.actual_high_compute_pressure.to_numpy(bool)
        for prediction_name, prediction_col in (
            ("raw", "raw_high_compute_pressure"),
            ("margin_adjusted", "adjusted_high_compute_pressure"),
        ):
            pred = group[prediction_col].to_numpy(bool)
            tp = int(np.sum(pred & actual))
            fp = int(np.sum(pred & ~actual))
            fn = int(np.sum(~pred & actual))
            tn = int(np.sum(~pred & ~actual))
            summaries.append({
                "gpu_type": gpu, "forecast_model": model,
                "decision_signal": prediction_name, "observations": len(group),
                "sm_threshold_pct": sm_pressure_threshold_pct,
                "actual_high_pressure_hours": int(actual.sum()),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "memory_guardrail_hours": int(group.memory_guardrail_triggered.sum()),
                "safe_scale_down_identifiable": False,
            })
    return rows.sort_values(["gpu_type", "forecast_model", "target_time_s"]).reset_index(drop=True), pd.DataFrame(summaries)
