"""Leave-one-GPU-out transfer evaluation for GPU pressure policies.

For each held-out GPU, calibration margins and alert thresholds are pooled
from the other GPUs' validation data only. The held-out GPU's validation
labels are not used to select its transferred policy. Forecast generation
remains per-GPU expanding-history/online; this evaluates policy transfer, not
zero-shot forecasting-model transfer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gpuflux.false_positive_aware_policy import _binary_metrics, _select_threshold


MODEL_COLUMNS = {
    "seasonal_pred": "seasonal_pred",
    "ridge_base_pred": "ridge_base_pred",
    "ridge_app_pred": "ridge_app_pred",
}


def _validation_split(group: pd.DataFrame, pressure_threshold_pct: float,
                      minimum_calibration_rows: int) -> int:
    labels = group.target_sm_util_pct.to_numpy(float) >= pressure_threshold_pct
    candidates = [
        i for i in range(minimum_calibration_rows, len(group) - 1)
        if len(np.unique(labels[i:])) == 2
    ]
    if not candidates:
        raise ValueError(
            "Source validation window cannot provide both classes in "
            "a disjoint threshold-selection suffix"
        )
    midpoint = len(group) / 2
    return min(candidates, key=lambda i: (abs(i - midpoint), i))


def evaluate_cross_gpu_policy_transfer(
    aligned: pd.DataFrame,
    forecasts: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    pressure_threshold_pct: float = 15.0,
    minimum_recall: float = 0.90,
    coverage: float = 0.90,
    minimum_calibration_rows: int = 8,
    prediction_floor: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate pooled source-GPU validation policies on each held-out GPU."""
    if not 0 < pressure_threshold_pct <= 100:
        raise ValueError("pressure_threshold_pct must be in (0, 100]")
    if not 0 < minimum_recall < 1:
        raise ValueError("minimum_recall must be in (0, 1)")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    if minimum_calibration_rows < 2 or prediction_floor <= 0:
        raise ValueError("Invalid calibration row count or prediction floor")
    required_a = {"gpu_type", "time_s", "mean_sm_util"}
    required_f = {
        "gpu_type", "target_time_s", "issued_time_s", "actual",
        *MODEL_COLUMNS.values(),
    }
    required_m = {"gpu_type", "time_s", "partition"}
    for label, data, required in (
        ("aligned", aligned, required_a),
        ("forecasts", forecasts, required_f),
        ("manifest", manifest, required_m),
    ):
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
    if aligned.empty or forecasts.empty or manifest.empty:
        raise ValueError("Inputs must be nonempty")
    if forecasts.duplicated(["gpu_type", "target_time_s"]).any():
        raise ValueError("Duplicate GPU/target forecast rows")
    partition = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"}
    )
    frame = forecasts.merge(
        partition, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one"
    )
    if frame.partition.isna().any() or (frame.partition == "embargo").any():
        raise ValueError("Forecast targets must map to non-embargo manifest rows")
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
    numeric = ["actual", "issue_sm_util_pct", "target_sm_util_pct", *MODEL_COLUMNS.values()]
    if frame[numeric].isna().any().any() or not np.isfinite(
        frame[numeric].to_numpy(float)
    ).all():
        raise ValueError("Forecasts must join to finite telemetry and predictions")
    gpu_names = sorted(frame.gpu_type.unique())
    if len(gpu_names) < 2:
        raise ValueError("Cross-GPU transfer requires at least two GPU types")
    if (((frame[numeric] < 0) | (frame[numeric] > 100)).to_numpy()).any():
        raise ValueError("Telemetry and predictions must be in [0, 100]")
    validation_by_gpu = {}
    test_by_gpu = {}
    split_by_gpu = {}
    for gpu in gpu_names:
        group = frame[frame.gpu_type == gpu]
        validation = group[group.partition == "validation"].sort_values("target_time_s")
        test = group[group.partition == "test"].sort_values("target_time_s")
        if validation.empty or test.empty:
            raise ValueError(f"{gpu}: validation and test partitions are required")
        split = _validation_split(
            validation, pressure_threshold_pct, minimum_calibration_rows
        )
        validation_by_gpu[gpu] = (
            validation.iloc[:split], validation.iloc[split:]
        )
        test_by_gpu[gpu] = test
        split_by_gpu[gpu] = split

    result_rows, transfer_rows = [], []
    for heldout_gpu in gpu_names:
        source_gpus = [gpu for gpu in gpu_names if gpu != heldout_gpu]
        heldout_test = test_by_gpu[heldout_gpu]
        actual_test = (
            heldout_test.target_sm_util_pct.to_numpy(float) >= pressure_threshold_pct
        )
        if len(np.unique(actual_test)) < 2:
            raise ValueError(f"{heldout_gpu}: held-out test must contain both classes")

        for model, column in MODEL_COLUMNS.items():
            calibration_errors = []
            source_actual, source_adjusted = [], []
            source_calibration_n = 0
            source_selection_n = 0
            for source_gpu in source_gpus:
                calibration, selection = validation_by_gpu[source_gpu]
                pred = calibration[column].to_numpy(float)
                actual = calibration.actual.to_numpy(float)
                calibration_errors.extend(
                    ((actual - pred) / np.maximum(pred, prediction_floor)).tolist()
                )
                source_calibration_n += len(calibration)
                source_selection_n += len(selection)
                source_actual.extend(
                    (selection.target_sm_util_pct.to_numpy(float)
                     >= pressure_threshold_pct).tolist()
                )
            margin = max(
                0.0,
                float(np.quantile(calibration_errors, coverage, method="higher"))
            )
            for source_gpu in source_gpus:
                _, selection = validation_by_gpu[source_gpu]
                source_adjusted.extend(
                    np.minimum(
                        100.0,
                        selection[column].to_numpy(float) * (1.0 + margin)
                    ).tolist()
                )
            selected_threshold, validation_metrics = _select_threshold(
                np.asarray(source_actual, dtype=bool),
                np.asarray(source_adjusted, dtype=float),
                minimum_recall,
            )
            raw = heldout_test[column].to_numpy(float)
            adjusted = np.minimum(100.0, raw * (1.0 + margin))
            signals = {
                "reactive_fixed_threshold":
                    heldout_test.issue_sm_util_pct.to_numpy(float) >= pressure_threshold_pct,
                "predictive_raw_fixed_threshold": raw >= pressure_threshold_pct,
                "predictive_adjusted_fixed_threshold": adjusted >= pressure_threshold_pct,
                "predictive_adjusted_cross_gpu_transferred":
                    adjusted >= selected_threshold,
            }
            transfer_rows.append({
                "heldout_gpu": heldout_gpu,
                "source_gpus": "|".join(source_gpus),
                "forecast_model": model,
                "source_calibration_rows": source_calibration_n,
                "source_threshold_selection_rows": source_selection_n,
                "heldout_gpu_validation_rows_used": 0,
                "pooled_safety_margin": margin,
                "selected_transferred_threshold_pct": selected_threshold,
                "source_validation_recall": validation_metrics["recall"],
                "source_validation_precision": validation_metrics["precision"],
                "source_validation_false_positives": validation_metrics["fp"],
                "source_validation_recall_constraint_met":
                    validation_metrics["recall_constraint_met"],
                "policy_transfer": "leave_one_gpu_out",
                "forecast_transfer_scope":
                    "per_gpu_expanding_history_forecaster_policy_only",
            })
            for signal, predicted in signals.items():
                metrics = _binary_metrics(actual_test, predicted)
                result_rows.append({
                    "heldout_gpu": heldout_gpu, "forecast_model": model,
                    "signal": signal, "test_hours": len(heldout_test),
                    "pressure_threshold_pct": pressure_threshold_pct,
                    "transferred_threshold_pct": (
                        selected_threshold
                        if signal == "predictive_adjusted_cross_gpu_transferred"
                        else pressure_threshold_pct
                    ),
                    **metrics,
                    "alert_transitions": int(np.sum(predicted[1:] != predicted[:-1])),
                    "safe_scale_down_identifiable": False,
                    "request_latency_or_slo_measured": False,
                })
    return (
        pd.DataFrame(result_rows).sort_values(
            ["heldout_gpu", "forecast_model", "signal"]
        ).reset_index(drop=True),
        pd.DataFrame(transfer_rows).sort_values(
            ["heldout_gpu", "forecast_model"]
        ).reset_index(drop=True),
    )
