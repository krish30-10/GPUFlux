import numpy as np
import pandas as pd
import pytest

from gpuflux.false_positive_aware_policy import (
    _select_threshold, evaluate_false_positive_aware_policy,
)
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest


def test_threshold_selector_respects_recall_and_reduces_false_positives():
    actual = np.array([True, True, False, False, False, False])
    scores = np.array([90, 80, 70, 60, 20, 10], dtype=float)
    threshold, metrics = _select_threshold(actual, scores, 1.0)
    assert threshold == 80
    assert metrics["recall"] == 1.0
    assert metrics["fp"] == 0


def _fixture():
    rows = []
    for gpu in ("A",):
        for hour in range(40):
            sm = 30.0 if hour % 4 in (2, 3) else 5.0
            qps = 2.0 if sm >= 30 else 0.5
            rows.append({
                "gpu_type": gpu, "time_s": hour * 3600,
                "mean_sm_util": sm, "qps_norm": qps,
                "allocated_gpu": 4, "mean_gpu_mem": 70.0,
            })
    aligned = pd.DataFrame(rows)
    manifest = build_split_manifest(aligned, TemporalSplit(20, 30, 40, 1))
    forecasts = []
    for hour in range(21, 40):
        actual = aligned.loc[hour, "mean_sm_util"]
        previous = aligned.loc[hour - 1, "mean_sm_util"]
        pred = 25.0 if previous >= 30 else 10.0
        forecasts.append({
            "gpu_type": "A", "target_time_s": hour * 3600,
            "issued_time_s": (hour - 1) * 3600, "actual": actual,
            "seasonal_pred": previous, "ridge_base_pred": pred,
            "ridge_app_pred": pred,
        })
    forecast_frame = pd.DataFrame(forecasts)
    eligible = manifest.loc[
        manifest.partition.isin(["validation", "test"]),
        ["gpu_type", "time_s"],
    ].rename(columns={"time_s": "target_time_s"})
    forecast_frame = forecast_frame.merge(
        eligible, on=["gpu_type", "target_time_s"], how="inner",
        validate="one_to_one",
    )
    return aligned, forecast_frame, manifest


def test_end_to_end_keeps_validation_selection_disjoint_from_test():
    aligned, forecasts, manifest = _fixture()
    summary, selection, test = evaluate_false_positive_aware_policy(
        aligned, forecasts, manifest, minimum_calibration_rows=3,
        minimum_recall=0.8, coverage=0.8,
    )
    assert len(selection) == 3
    assert set(selection.calibration_rows) == {4}
    assert set(selection.threshold_selection_rows) == {5}
    assert set(selection.test_rows) == {9}
    assert set(summary.signal) == {
        "reactive_fixed_threshold", "predictive_raw_fixed_threshold",
        "predictive_adjusted_fixed_threshold",
        "predictive_adjusted_validation_tuned",
    }
    assert not summary.safe_scale_down_identifiable.any()
    assert not summary.request_latency_or_slo_measured.any()
    assert len(test) == 9


def test_test_actual_changes_do_not_change_selected_threshold():
    aligned, forecasts, manifest = _fixture()
    args = dict(minimum_calibration_rows=3, minimum_recall=0.8, coverage=0.8)
    _, first, _ = evaluate_false_positive_aware_policy(
        aligned, forecasts, manifest, **args
    )
    changed = forecasts.copy()
    changed.loc[changed.target_time_s >= 31 * 3600, "actual"] = 99.0
    _, second, _ = evaluate_false_positive_aware_policy(
        aligned, changed, manifest, **args
    )
    assert first.selected_threshold_pct.tolist() == second.selected_threshold_pct.tolist()


def test_rejects_invalid_recall_target():
    aligned, forecasts, manifest = _fixture()
    with pytest.raises(ValueError, match="minimum_recall"):
        evaluate_false_positive_aware_policy(
            aligned, forecasts, manifest, minimum_recall=1.0
        )
