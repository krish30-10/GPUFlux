import numpy as np
import pandas as pd
import pytest

from gpuflux.risk_policy import (
    evaluate_risk_policy_on_test, select_risk_calibrated_policy,
)
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest


def fixture_data():
    rows = []
    for gpu in ("A", "B"):
        for hour in range(40):
            actual = 5.0 if hour % 4 else 25.0
            pred = actual - (4.0 if hour % 4 == 0 else 0.0)
            rows.append({
                "gpu_type": gpu, "time_s": hour * 3600,
                "mean_sm_util": actual, "seasonal_pred": pred,
                "ridge_base_pred": pred + 1.0, "ridge_app_pred": pred + 0.5,
            })
    aligned = pd.DataFrame(rows)
    manifest = build_split_manifest(aligned, TemporalSplit(20, 30, 40, 1))
    forecasts = []
    for row in rows:
        hour = row["time_s"] // 3600
        if hour in (20, 30):
            continue
        if hour < 20:
            continue
        forecasts.append({
            "gpu_type": row["gpu_type"], "target_time_s": row["time_s"],
            "issued_time_s": row["time_s"] - 3600, "actual": row["mean_sm_util"],
            "seasonal_pred": row["seasonal_pred"],
            "ridge_base_pred": row["ridge_base_pred"],
            "ridge_app_pred": row["ridge_app_pred"],
        })
    return manifest, pd.DataFrame(forecasts)


def test_policy_selection_uses_validation_and_returns_one_policy_per_model_gpu():
    manifest, forecasts = fixture_data()
    selected = select_risk_calibrated_policy(
        forecasts, manifest, minimum_validation_rows=5,
        minimum_recall=0.8, maximum_false_positive_rate=0.5,
    )
    assert len(selected) == 6
    assert selected.validation_rows.eq(9).all()
    assert selected.selected_margin.ge(0).all()
    assert selected.selected_threshold_pct.between(0, 100).all()


def test_test_labels_cannot_change_selected_policy():
    manifest, forecasts = fixture_data()
    kwargs = dict(minimum_validation_rows=5, minimum_recall=0.8,
                  maximum_false_positive_rate=0.5)
    first = select_risk_calibrated_policy(forecasts, manifest, **kwargs)
    changed = forecasts.copy()
    test_mask = changed.target_time_s >= 31 * 3600
    changed.loc[test_mask, "actual"] = 99.0
    second = select_risk_calibrated_policy(changed, manifest, **kwargs)
    pd.testing.assert_frame_equal(first, second)


def test_evaluation_reports_only_test_partition_and_three_policy_variants():
    manifest, forecasts = fixture_data()
    selected = select_risk_calibrated_policy(
        forecasts, manifest, minimum_validation_rows=5,
        minimum_recall=0.8, maximum_false_positive_rate=0.5,
    )
    detail, summary = evaluate_risk_policy_on_test(
        forecasts, manifest, selected, fixed_threshold_pct=15.0)
    assert set(detail.target_time_s) == {h * 3600 for h in range(31, 40)}
    assert set(summary.policy) == {
        "raw_fixed_threshold", "legacy_validation_margin", "risk_calibrated"
    }
    assert len(summary) == 18
    assert (detail.issued_time_s < detail.target_time_s).all()


def test_embargo_forecasts_are_rejected():
    manifest, forecasts = fixture_data()
    injected = pd.DataFrame([{
        "gpu_type": "A", "target_time_s": 30 * 3600,
        "issued_time_s": 29 * 3600, "actual": 25.0,
        "seasonal_pred": 20.0, "ridge_base_pred": 20.0,
        "ridge_app_pred": 20.0,
    }])
    with pytest.raises(ValueError, match="embargo"):
        select_risk_calibrated_policy(
            pd.concat([forecasts, injected], ignore_index=True), manifest,
            minimum_validation_rows=5,
        )


def test_invalid_risk_constraints_are_rejected():
    manifest, forecasts = fixture_data()
    with pytest.raises(ValueError, match="minimum_recall"):
        select_risk_calibrated_policy(forecasts, manifest, minimum_recall=0)
