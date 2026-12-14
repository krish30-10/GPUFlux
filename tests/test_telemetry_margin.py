import numpy as np
import pandas as pd
import pytest
from gpuflux.telemetry_margin import calibrate_telemetry_margins, summarize_telemetry_margin_test
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest

def fixture_data():
    aligned = pd.DataFrame([
        {"gpu_type": gpu, "time_s": h * 3600,
         "mean_sm_util": 20.0 + h, "qps_norm": 1.0 + h / 10}
        for gpu in ("A", "B") for h in range(12)])
    manifest = build_split_manifest(aligned, TemporalSplit(5, 9, 12))
    forecasts = []
    for gpu in ("A", "B"):
        for h in range(3, 12):
            if h in (5, 9):  # both embargo hours are excluded from scored forecasts
                continue
            actual = 20.0 + h
            pred = actual - (2.0 if h % 2 else 0.0)
            forecasts.append({"gpu_type": gpu, "target_time_s": h * 3600,
                "issued_time_s": (h - 1) * 3600, "actual": actual,
                "seasonal_pred": pred, "ridge_base_pred": pred})
    return manifest, pd.DataFrame(forecasts)

def test_calibrates_validation_and_scores_later_test_only():
    manifest, forecasts = fixture_data()
    calibration, detail = calibrate_telemetry_margins(
        forecasts, manifest, forecast_columns=("seasonal_pred",),
        coverage=0.75, minimum_calibration_rows=3)
    assert set(calibration.calibration_partition) == {"validation"}
    assert set(detail.target_time_s) == {10 * 3600, 11 * 3600}
    assert (detail.issued_time_s < detail.target_time_s).all()
    assert (detail.adjusted_prediction >= detail.raw_prediction).all()
    assert calibration.safety_margin.iloc[0] >= 0

def test_test_actuals_cannot_change_calibration_margin():
    manifest, forecasts = fixture_data()
    args = dict(forecast_columns=("seasonal_pred",), coverage=0.75, minimum_calibration_rows=3)
    first, _ = calibrate_telemetry_margins(forecasts, manifest, **args)
    changed = forecasts.copy()
    changed.loc[changed.target_time_s >= 10 * 3600, "actual"] = 99.0
    second, _ = calibrate_telemetry_margins(changed, manifest, **args)
    assert first.safety_margin.iloc[0] == pytest.approx(second.safety_margin.iloc[0])

def test_embargo_targets_are_rejected():
    manifest, forecasts = fixture_data()
    # Inject an otherwise valid forecast for hour 9, the explicit embargo.
    forecasts = pd.concat([forecasts, pd.DataFrame([{
        "gpu_type": "A", "target_time_s": 9 * 3600,
        "issued_time_s": 8 * 3600, "actual": 29.0,
        "seasonal_pred": 27.0, "ridge_base_pred": 27.0,
    }])], ignore_index=True)
    with pytest.raises(ValueError, match="embargo"):
        calibrate_telemetry_margins(forecasts, manifest,
            forecast_columns=("seasonal_pred",), coverage=0.75, minimum_calibration_rows=3)

def test_insufficient_validation_history_is_rejected():
    manifest, forecasts = fixture_data()
    forecasts = forecasts[forecasts.target_time_s != 6 * 3600]
    with pytest.raises(ValueError, match="calibration rows"):
        calibrate_telemetry_margins(forecasts, manifest,
            forecast_columns=("seasonal_pred",), coverage=0.75, minimum_calibration_rows=4)

def test_summary_reports_accuracy_and_coverage():
    manifest, forecasts = fixture_data()
    _, detail = calibrate_telemetry_margins(forecasts, manifest,
        forecast_columns=("seasonal_pred",), coverage=0.75, minimum_calibration_rows=3)
    summary = summarize_telemetry_margin_test(detail)
    assert len(summary) == 2
    assert summary.test_rows.tolist() == [2, 2]
    assert np.isfinite(summary.adjusted_mae).all()
    assert summary.empirical_coverage.between(0, 1).all()
