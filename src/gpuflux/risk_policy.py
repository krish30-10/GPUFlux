"""Validation-selected risk/false-alarm policy for telemetry pressure signals.

Selection uses validation forecasts only. The later test partition is evaluated
once after each GPU/model policy (margin and threshold) has been frozen.
This emits review signals, never GPU-count commands.
"""
from __future__ import annotations

from math import isfinite
from typing import Sequence

import numpy as np
import pandas as pd

from .temporal_validation import assert_forecast_provenance


DEFAULT_FORECAST_COLUMNS = ("seasonal_pred", "ridge_base_pred", "ridge_app_pred")


def _confusion(actual: np.ndarray, predicted: np.ndarray) -> dict:
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision), "recall": float(recall),
        "false_positive_rate": float(fpr),
    }


def select_risk_calibrated_policy(
    forecasts: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    forecast_columns: Sequence[str] = DEFAULT_FORECAST_COLUMNS,
    candidate_margins: Sequence[float] = (0.0, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0),
    candidate_thresholds: Sequence[float] = (10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0),
    minimum_recall: float = 0.90,
    maximum_false_positive_rate: float = 0.15,
    minimum_validation_rows: int = 12,
) -> pd.DataFrame:
    """Choose a per-GPU/model margin and pressure threshold on validation only.

    Feasible candidates must satisfy both predeclared risk constraints. Among
    feasible candidates, maximize precision, then minimize false-positive
    rate, then prefer the smaller margin and higher threshold. If none is
    feasible, prioritize recall, then false-positive rate and precision; the
    result is explicitly marked infeasible rather than presented as safe.
    """
    required = {"gpu_type", "target_time_s", "issued_time_s", "actual", *forecast_columns}
    missing = required - set(forecasts.columns)
    if missing:
        raise ValueError(f"Missing forecast columns: {sorted(missing)}")
    if not forecast_columns or len(set(forecast_columns)) != len(forecast_columns):
        raise ValueError("forecast_columns must be nonempty and unique")
    if not candidate_margins or not candidate_thresholds:
        raise ValueError("candidate margins and thresholds must be nonempty")
    margins = sorted(set(float(x) for x in candidate_margins))
    thresholds = sorted(set(float(x) for x in candidate_thresholds))
    if any(not isfinite(x) or x < 0 for x in margins):
        raise ValueError("candidate margins must be finite and nonnegative")
    if any(not isfinite(x) or not 0 < x <= 100 for x in thresholds):
        raise ValueError("candidate thresholds must be finite and in (0, 100]")
    if not isfinite(minimum_recall) or not 0 < minimum_recall <= 1:
        raise ValueError("minimum_recall must be in (0, 1]")
    if not isfinite(maximum_false_positive_rate) or not 0 <= maximum_false_positive_rate <= 1:
        raise ValueError("maximum_false_positive_rate must be in [0, 1]")
    if not isinstance(minimum_validation_rows, int) or minimum_validation_rows < 1:
        raise ValueError("minimum_validation_rows must be a positive integer")

    assert_forecast_provenance(forecasts, manifest)
    partitions = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"})
    frame = forecasts.merge(
        partitions, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one")
    if frame.partition.isna().any():
        raise ValueError("Forecast target missing from temporal manifest")
    validation = frame[frame.partition == "validation"].copy()
    if validation.empty:
        raise ValueError("No validation forecasts available")
    actual_all = pd.to_numeric(validation.actual, errors="coerce").to_numpy(float)
    if not np.isfinite(actual_all).all() or ((actual_all < 0) | (actual_all > 100)).any():
        raise ValueError("Validation actuals must be finite and in [0, 100]")

    selected = []
    for gpu, group in validation.groupby("gpu_type", sort=True):
        for model in forecast_columns:
            rows = group[["actual", model]].copy()
            rows[model] = pd.to_numeric(rows[model], errors="coerce")
            if rows[model].isna().any() or not np.isfinite(rows[model].to_numpy(float)).all():
                raise ValueError(f"{gpu}/{model}: validation predictions must be finite")
            if ((rows[model] < 0) | (rows[model] > 100)).any():
                raise ValueError(f"{gpu}/{model}: predictions must be in [0, 100]")
            if len(rows) < minimum_validation_rows:
                raise ValueError(
                    f"{gpu}/{model}: only {len(rows)} validation rows; "
                    f"need {minimum_validation_rows}")
            candidates = []
            for threshold in thresholds:
                actual = rows.actual.to_numpy(float) >= threshold
                positives = int(actual.sum())
                if positives == 0:
                    continue
                for margin in margins:
                    adjusted = np.minimum(100.0, rows[model].to_numpy(float) * (1.0 + margin))
                    predicted = adjusted >= threshold
                    metrics = _confusion(actual, predicted)
                    feasible = (
                        metrics["recall"] >= minimum_recall
                        and np.isfinite(metrics["false_positive_rate"])
                        and metrics["false_positive_rate"] <= maximum_false_positive_rate
                    )
                    candidates.append({
                        "gpu_type": gpu, "forecast_model": model,
                        "selected_margin": margin, "selected_threshold_pct": threshold,
                        "validation_rows": len(rows), "validation_positive_hours": positives,
                        "minimum_recall": minimum_recall,
                        "maximum_false_positive_rate": maximum_false_positive_rate,
                        "validation_feasible": bool(feasible), **metrics,
                    })
            if not candidates:
                raise ValueError(f"{gpu}/{model}: no validation threshold has positive cases")
            feasible_candidates = [x for x in candidates if x["validation_feasible"]]
            if feasible_candidates:
                best = min(feasible_candidates, key=lambda x: (
                    -x["precision"], x["false_positive_rate"],
                    x["selected_margin"], -x["selected_threshold_pct"]))
            else:
                best = min(candidates, key=lambda x: (
                    -x["recall"], x["false_positive_rate"],
                    -np.nan_to_num(x["precision"], nan=-1.0),
                    x["selected_margin"], -x["selected_threshold_pct"]))
            selected.append(best)
    return pd.DataFrame(selected)


def evaluate_risk_policy_on_test(
    forecasts: pd.DataFrame,
    manifest: pd.DataFrame,
    selected_policies: pd.DataFrame,
    *,
    forecast_columns: Sequence[str] = DEFAULT_FORECAST_COLUMNS,
    fixed_threshold_pct: float = 15.0,
    legacy_margins: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate frozen policies on test rows; test labels never alter selection."""
    assert_forecast_provenance(forecasts, manifest)
    parts = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"})
    frame = forecasts.merge(parts, on=["gpu_type", "target_time_s"],
                            how="left", validate="one_to_one")
    test = frame[frame.partition == "test"].copy()
    if test.empty:
        raise ValueError("No held-out test forecasts available")
    selected_required = {"gpu_type", "forecast_model", "selected_margin",
                         "selected_threshold_pct", "validation_feasible"}
    if selected_required - set(selected_policies.columns):
        raise ValueError("selected_policies is missing required selection fields")
    policy_rows = []
    legacy_lookup = {}
    if legacy_margins is not None:
        required = {"gpu_type", "forecast_model", "safety_margin"}
        if required - set(legacy_margins.columns):
            raise ValueError("legacy_margins requires gpu_type, forecast_model, safety_margin")
        legacy_lookup = {
            (r.gpu_type, r.forecast_model): float(r.safety_margin)
            for r in legacy_margins.itertuples(index=False)
        }
    for policy in selected_policies.itertuples(index=False):
        group = test[test.gpu_type == policy.gpu_type]
        if group.empty:
            raise ValueError(f"No test forecasts for {policy.gpu_type}")
        if policy.forecast_model not in forecast_columns:
            raise ValueError(f"Unknown forecast model: {policy.forecast_model}")
        for row in group.itertuples(index=False):
            raw = float(getattr(row, policy.forecast_model))
            actual_value = float(row.actual)
            for label, margin, threshold in (
                ("raw_fixed_threshold", 0.0, fixed_threshold_pct),
                ("legacy_validation_margin", legacy_lookup.get(
                    (policy.gpu_type, policy.forecast_model), 0.0), fixed_threshold_pct),
                ("risk_calibrated", float(policy.selected_margin),
                 float(policy.selected_threshold_pct)),
            ):
                adjusted = min(100.0, raw * (1.0 + margin))
                actual_high = actual_value >= threshold
                predicted_high = adjusted >= threshold
                policy_rows.append({
                    "gpu_type": policy.gpu_type, "forecast_model": policy.forecast_model,
                    "target_time_s": float(row.target_time_s),
                    "issued_time_s": float(row.issued_time_s),
                    "policy": label, "threshold_sm_pct": threshold,
                    "safety_margin": margin, "actual_sm_pct": actual_value,
                    "adjusted_prediction_sm_pct": adjusted,
                    "actual_high_pressure": bool(actual_high),
                    "predicted_high_pressure": bool(predicted_high),
                    "validation_feasible": bool(policy.validation_feasible)
                    if label == "risk_calibrated" else True,
                })
    detail = pd.DataFrame(policy_rows)
    summaries = []
    for (gpu, model, policy), group in detail.groupby(
        ["gpu_type", "forecast_model", "policy"], sort=True):
        metrics = _confusion(
            group.actual_high_pressure.to_numpy(bool),
            group.predicted_high_pressure.to_numpy(bool))
        summaries.append({
            "gpu_type": gpu, "forecast_model": model, "policy": policy,
            "test_rows": len(group),
            "threshold_sm_pct": float(group.threshold_sm_pct.iloc[0]),
            "safety_margin": float(group.safety_margin.iloc[0]),
            "validation_feasible": bool(group.validation_feasible.iloc[0]),
            **metrics,
        })
    return detail.sort_values(
        ["gpu_type", "forecast_model", "policy", "target_time_s"]
    ).reset_index(drop=True), pd.DataFrame(summaries)
