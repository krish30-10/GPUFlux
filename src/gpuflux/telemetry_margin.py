"""Chronological safety-margin calibration from observed telemetry forecasts."""
from __future__ import annotations
from math import isfinite
from typing import Sequence
import numpy as np
import pandas as pd
from .temporal_validation import assert_forecast_provenance

DEFAULT_FORECAST_COLUMNS = ("seasonal_pred", "ridge_base_pred", "ridge_app_pred")

def calibrate_telemetry_margins(
    forecasts: pd.DataFrame, manifest: pd.DataFrame, *,
    forecast_columns: Sequence[str] = DEFAULT_FORECAST_COLUMNS,
    coverage: float = 0.90, minimum_calibration_rows: int = 8,
    prediction_floor: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate per-GPU/model margin on validation rows; score only later test rows."""
    required = {"gpu_type", "target_time_s", "issued_time_s", "actual", *forecast_columns}
    missing = required.difference(forecasts.columns)
    if missing:
        raise ValueError(f"Missing forecast columns: {sorted(missing)}")
    if not isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("coverage must be finite and in (0, 1)")
    if not isinstance(minimum_calibration_rows, int) or minimum_calibration_rows < 1:
        raise ValueError("minimum_calibration_rows must be a positive integer")
    if not isfinite(prediction_floor) or prediction_floor <= 0:
        raise ValueError("prediction_floor must be positive and finite")
    if not forecast_columns or len(set(forecast_columns)) != len(forecast_columns):
        raise ValueError("forecast_columns must be nonempty and unique")
    assert_forecast_provenance(forecasts, manifest)
    parts = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"})
    frame = forecasts.merge(parts, on=["gpu_type", "target_time_s"],
                             how="left", validate="one_to_one")
    if frame["partition"].isna().any():
        raise ValueError("Forecast targets missing from temporal manifest")
    actual_all = pd.to_numeric(frame["actual"], errors="coerce")
    if not np.isfinite(actual_all).all() or ((actual_all < 0) | (actual_all > 100)).any():
        raise ValueError("Actual SM utilisation must be finite and in [0, 100]")
    calibration_rows, test_rows = [], []
    for gpu, group in frame.groupby("gpu_type", sort=True):
        validation = group[group.partition == "validation"]
        test = group[group.partition == "test"]
        if validation.empty or test.empty:
            raise ValueError(f"{gpu}: validation and test targets are both required")
        for column in forecast_columns:
            pred = pd.to_numeric(validation[column], errors="coerce").to_numpy(float)
            if not np.isfinite(pred).all() or ((pred < 0) | (pred > 100)).any():
                raise ValueError(f"{gpu}/{column}: predictions must be finite and in [0, 100]")
            if len(validation) < minimum_calibration_rows:
                raise ValueError(f"{gpu}/{column}: only {len(validation)} calibration rows; need {minimum_calibration_rows}")
            actual = validation.actual.to_numpy(float)
            ratio_error = (actual - pred) / np.maximum(pred, prediction_floor)
            margin = max(0.0, float(np.quantile(ratio_error, coverage, method="higher")))
            calibration_rows.append({
                "gpu_type": gpu, "forecast_model": column,
                "calibration_partition": "validation",
                "calibration_rows": len(validation), "coverage_target": coverage,
                "prediction_floor": prediction_floor, "safety_margin": margin,
                "calibration_underforecast_rate": float(np.mean(actual > pred)),
                "calibration_mae": float(np.mean(np.abs(actual - pred))),
            })
            test_pred = pd.to_numeric(test[column], errors="coerce").to_numpy(float)
            if not np.isfinite(test_pred).all() or ((test_pred < 0) | (test_pred > 100)).any():
                raise ValueError(f"{gpu}/{column}: test predictions must be finite and in [0, 100]")
            test_actual = test.actual.to_numpy(float)
            adjusted = np.minimum(100.0, test_pred * (1.0 + margin))
            for i, (_, source) in enumerate(test.iterrows()):
                test_rows.append({
                    "gpu_type": gpu, "forecast_model": column,
                    "target_time_s": float(source.target_time_s),
                    "issued_time_s": float(source.issued_time_s),
                    "actual": float(test_actual[i]), "raw_prediction": float(test_pred[i]),
                    "safety_margin": margin, "adjusted_prediction": float(adjusted[i]),
                    "raw_absolute_error": float(abs(test_actual[i] - test_pred[i])),
                    "adjusted_absolute_error": float(abs(test_actual[i] - adjusted[i])),
                    "covered": bool(test_actual[i] <= adjusted[i]),
                    "underforecast": bool(test_actual[i] > adjusted[i]),
                    "overforecast_amount": float(max(0.0, adjusted[i] - test_actual[i])),
                })
    return pd.DataFrame(calibration_rows), pd.DataFrame(test_rows)

def summarize_telemetry_margin_test(test_detail: pd.DataFrame) -> pd.DataFrame:
    """Summarize held-out forecast accuracy and empirical coverage by GPU/model."""
    required = {"gpu_type", "forecast_model", "actual", "raw_prediction",
                "adjusted_prediction", "raw_absolute_error", "adjusted_absolute_error",
                "covered", "underforecast", "overforecast_amount"}
    missing = required.difference(test_detail.columns)
    if missing:
        raise ValueError(f"Missing test detail columns: {sorted(missing)}")
    if test_detail.empty:
        raise ValueError("test_detail must not be empty")
    rows = []
    for (gpu, model), group in test_detail.groupby(["gpu_type", "forecast_model"], sort=True):
        rows.append({
            "gpu_type": gpu, "forecast_model": model, "test_rows": len(group),
            "raw_mae": float(group.raw_absolute_error.mean()),
            "adjusted_mae": float(group.adjusted_absolute_error.mean()),
            "raw_rmse": float(np.sqrt(np.mean((group.actual - group.raw_prediction) ** 2))),
            "adjusted_rmse": float(np.sqrt(np.mean((group.actual - group.adjusted_prediction) ** 2))),
            "empirical_coverage": float(group.covered.mean()),
            "underforecast_rate": float(group.underforecast.mean()),
            "mean_overforecast_amount": float(group.overforecast_amount.mean()),
            "mean_safety_margin": float(group.safety_margin.mean()),
        })
    return pd.DataFrame(rows)
