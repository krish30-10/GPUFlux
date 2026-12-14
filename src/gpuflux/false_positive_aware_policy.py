"""Validation-tuned, false-positive-aware pressure policy evaluation.

Calibration and decision-threshold selection use disjoint chronological
subsets of the validation window. The final test window is untouched until
all per-GPU/model margins and thresholds are frozen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _binary_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
        "alert_hours": int(predicted.sum()),
    }


def _select_threshold(actual: np.ndarray, scores: np.ndarray,
                      minimum_recall: float) -> tuple[float, dict]:
    """Minimize false positives subject to validation recall constraint."""
    candidates = np.unique(np.concatenate(([0.0], scores, [100.0])))
    evaluated = []
    for threshold in candidates:
        metrics = _binary_metrics(actual, scores >= threshold)
        evaluated.append((float(threshold), metrics))
    feasible = [(t, m) for t, m in evaluated if m["recall"] >= minimum_recall]
    if feasible:
        # Among recall-feasible thresholds, minimize FP, then alert volume,
        # then prefer the higher threshold for a more conservative policy.
        threshold, metrics = min(
            feasible, key=lambda item: (
                item[1]["fp"], item[1]["alert_hours"], -item[0]
            )
        )
        feasible_flag = True
    else:
        # Explicit fallback: maximize recall, then minimize FP/alert volume.
        threshold, metrics = min(
            evaluated, key=lambda item: (
                -item[1]["recall"], item[1]["fp"],
                item[1]["alert_hours"], -item[0]
            )
        )
        feasible_flag = False
    return threshold, {**metrics, "recall_constraint_met": feasible_flag}


def evaluate_false_positive_aware_policy(
    aligned: pd.DataFrame,
    forecasts: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    pressure_threshold_pct: float = 15.0,
    minimum_recall: float = 0.90,
    coverage: float = 0.90,
    minimum_calibration_rows: int = 8,
    prediction_floor: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calibrate, select thresholds, then evaluate fixed policies on held-out test.

    Validation is divided chronologically into a calibration prefix and a
    disjoint threshold-selection suffix. The test partition is never used for
    either operation. Reactive decisions use issue-time observed SM. The
    target-hour SM label is used only for validation selection/test scoring.
    """
    for name, value, upper_open in (
        ("pressure_threshold_pct", pressure_threshold_pct, False),
        ("minimum_recall", minimum_recall, True),
        ("coverage", coverage, True),
    ):
        valid = np.isfinite(value) and value > 0 and (
            value < 1 if upper_open else value <= 100
        )
        if not valid:
            raise ValueError(f"{name} is outside its valid range")
    if not isinstance(minimum_calibration_rows, int) or minimum_calibration_rows < 2:
        raise ValueError("minimum_calibration_rows must be an integer >= 2")
    if not np.isfinite(prediction_floor) or prediction_floor <= 0:
        raise ValueError("prediction_floor must be positive and finite")
    required_a = {"gpu_type", "time_s", "mean_sm_util"}
    required_f = {
        "gpu_type", "target_time_s", "issued_time_s", "actual",
        "seasonal_pred", "ridge_base_pred", "ridge_app_pred",
    }
    required_m = {"gpu_type", "time_s", "partition"}
    for label, frame, required in (
        ("aligned", aligned, required_a),
        ("forecasts", forecasts, required_f),
        ("manifest", manifest, required_m),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
    if aligned.empty or forecasts.empty or manifest.empty:
        raise ValueError("aligned, forecasts and manifest must be nonempty")
    if aligned.duplicated(["gpu_type", "time_s"]).any():
        raise ValueError("aligned must have unique GPU/time rows")
    if forecasts.duplicated(["gpu_type", "target_time_s"]).any():
        raise ValueError("forecasts must have unique GPU/target rows")

    partition = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"}
    )
    frame = forecasts.merge(
        partition, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one"
    )
    if frame.partition.isna().any():
        raise ValueError("Forecast targets missing from temporal manifest")
    if (frame.partition == "embargo").any():
        raise ValueError("Forecast set contains embargo targets")
    if not (frame.issued_time_s < frame.target_time_s).all():
        raise ValueError("Forecast issue time must precede target time")

    issue = aligned[["gpu_type", "time_s", "mean_sm_util"]].rename(
        columns={"time_s": "issued_time_s", "mean_sm_util": "issue_sm_util_pct"}
    )
    target = aligned[["gpu_type", "time_s", "mean_sm_util"]].rename(
        columns={"time_s": "target_time_s", "mean_sm_util": "target_sm_util_pct"}
    )
    frame = frame.merge(
        issue, on=["gpu_type", "issued_time_s"], how="left", validate="many_to_one"
    ).merge(
        target, on=["gpu_type", "target_time_s"], how="left", validate="many_to_one"
    )
    numeric = [
        "actual", "seasonal_pred", "ridge_base_pred", "ridge_app_pred",
        "issue_sm_util_pct", "target_sm_util_pct",
    ]
    if frame[numeric].isna().any().any() or not np.isfinite(
        frame[numeric].to_numpy(dtype=float)
    ).all():
        raise ValueError("Forecasts must join to finite issue and target telemetry")
    for col in numeric:
        if ((frame[col] < 0) | (frame[col] > 100)).any():
            raise ValueError(f"{col} must be in [0, 100]")

    model_columns = {
        "seasonal_pred": "seasonal_pred",
        "ridge_base_pred": "ridge_base_pred",
        "ridge_app_pred": "ridge_app_pred",
    }
    selection_rows = []
    test_groups = []

    for gpu, gpu_group in frame.groupby("gpu_type", sort=True):
        validation = gpu_group[gpu_group.partition == "validation"].sort_values(
            "target_time_s"
        )
        test = gpu_group[gpu_group.partition == "test"].sort_values("target_time_s")
        if validation.empty or test.empty:
            raise ValueError(f"{gpu}: validation and test rows are required")
        # Select a chronological validation boundary that leaves both pressure
        # classes in the threshold-selection suffix. This adapts only within
        # validation and never consults held-out test outcomes.
        validation_labels = (
            validation.target_sm_util_pct.to_numpy(float) >= pressure_threshold_pct
        )
        candidate_splits = [
            index for index in range(minimum_calibration_rows, len(validation) - 1)
            if len(np.unique(validation_labels[index:])) == 2
        ]
        if not candidate_splits:
            raise ValueError(
                f"{gpu}: validation window cannot provide both pressure classes "
                "in a disjoint threshold-selection suffix"
            )
        midpoint = len(validation) / 2
        split_at = min(candidate_splits, key=lambda index: (abs(index - midpoint), index))
        calibration_rows = validation.iloc[:split_at]
        threshold_rows = validation.iloc[split_at:]
        actual_cal = calibration_rows.actual.to_numpy(float)
        actual_select = validation_labels[split_at:]
        actual_test = (test.target_sm_util_pct.to_numpy(float) >= pressure_threshold_pct)
        if len(np.unique(actual_select)) < 2:
            # Threshold tuning on a one-class validation suffix is not defensible.
            raise ValueError(
                f"{gpu}: threshold-selection validation suffix must contain both classes"
            )
        if len(np.unique(actual_test)) < 2:
            raise ValueError(f"{gpu}: test window must contain both pressure classes")

        for model, column in model_columns.items():
            cal_pred = calibration_rows[column].to_numpy(float)
            ratio_error = (actual_cal - cal_pred) / np.maximum(cal_pred, prediction_floor)
            margin = max(
                0.0, float(np.quantile(ratio_error, coverage, method="higher"))
            )
            select_raw = threshold_rows[column].to_numpy(float)
            select_adjusted = np.minimum(100.0, select_raw * (1.0 + margin))
            chosen_threshold, validation_metrics = _select_threshold(
                actual_select, select_adjusted, minimum_recall
            )
            test_raw = test[column].to_numpy(float)
            test_adjusted = np.minimum(100.0, test_raw * (1.0 + margin))
            signals = {
                "reactive_fixed_threshold": (
                    test.issue_sm_util_pct.to_numpy(float) >= pressure_threshold_pct
                ),
                "predictive_raw_fixed_threshold": test_raw >= pressure_threshold_pct,
                "predictive_adjusted_fixed_threshold": (
                    test_adjusted >= pressure_threshold_pct
                ),
                "predictive_adjusted_validation_tuned": (
                    test_adjusted >= chosen_threshold
                ),
            }
            selection_rows.append({
                "gpu_type": gpu, "forecast_model": model,
                "calibration_rows": len(calibration_rows),
                "threshold_selection_rows": len(threshold_rows),
                "validation_split_index": split_at,
                "test_rows": len(test),
                "calibration_coverage_target": coverage,
                "calibrated_safety_margin": margin,
                "minimum_validation_recall": minimum_recall,
                "selected_threshold_pct": chosen_threshold,
                "validation_tp": validation_metrics["tp"],
                "validation_fp": validation_metrics["fp"],
                "validation_fn": validation_metrics["fn"],
                "validation_tn": validation_metrics["tn"],
                "validation_precision": validation_metrics["precision"],
                "validation_recall": validation_metrics["recall"],
                "validation_recall_constraint_met": validation_metrics[
                    "recall_constraint_met"
                ],
                "threshold_selection_method": (
                    "minimize_false_positives_subject_to_minimum_recall"
                ),
                "validation_split_method": (
                    "closest_midpoint_with_both_classes_in_selection_suffix"
                ),
            })
            for signal, predicted in signals.items():
                metrics = _binary_metrics(actual_test, predicted)
                test_groups.append({
                    "gpu_type": gpu, "forecast_model": model, "signal": signal,
                    "test_hours": len(test),
                    "pressure_threshold_pct": pressure_threshold_pct,
                    "selected_threshold_pct": (
                        chosen_threshold if signal == "predictive_adjusted_validation_tuned"
                        else pressure_threshold_pct
                    ),
                    **metrics,
                    "alert_transitions": int(np.sum(predicted[1:] != predicted[:-1])),
                    "safe_scale_down_identifiable": False,
                    "request_latency_or_slo_measured": False,
                })

    return (
        pd.DataFrame(test_groups).sort_values(
            ["gpu_type", "forecast_model", "signal"]
        ).reset_index(drop=True),
        pd.DataFrame(selection_rows).sort_values(
            ["gpu_type", "forecast_model"]
        ).reset_index(drop=True),
        frame[frame.partition == "test"].sort_values(
            ["gpu_type", "target_time_s"]
        ).reset_index(drop=True),
    )
