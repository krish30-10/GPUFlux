import numpy as np
import pandas as pd
import pytest

from gpuflux.cross_gpu_policy_transfer import evaluate_cross_gpu_policy_transfer
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest


def _fixture():
    rows = []
    for gpu_index, gpu in enumerate(("A", "B", "C")):
        for hour in range(40):
            phase = (hour + gpu_index) % 4
            sm = 35.0 if phase in (2, 3) else 5.0
            rows.append({
                "gpu_type": gpu, "time_s": hour * 3600,
                "mean_sm_util": sm, "qps_norm": 1.5 if sm > 20 else 0.5,
            })
    aligned = pd.DataFrame(rows)
    manifest = build_split_manifest(aligned, TemporalSplit(20, 30, 40, 1))
    forecasts = []
    for gpu in ("A", "B", "C"):
        group = aligned[aligned.gpu_type == gpu].reset_index(drop=True)
        for hour in range(21, 40):
            prev = float(group.loc[hour - 1, "mean_sm_util"])
            actual = float(group.loc[hour, "mean_sm_util"])
            forecasts.append({
                "gpu_type": gpu, "target_time_s": hour * 3600,
                "issued_time_s": (hour - 1) * 3600, "actual": actual,
                "seasonal_pred": prev,
                "ridge_base_pred": 0.9 * prev + 2,
                "ridge_app_pred": 0.85 * prev + 3,
            })
    forecast = pd.DataFrame(forecasts)
    eligible = manifest[manifest.partition.isin(["validation", "test"])][
        ["gpu_type", "time_s"]
    ].rename(columns={"time_s": "target_time_s"})
    forecast = forecast.merge(
        eligible, on=["gpu_type", "target_time_s"], how="inner",
        validate="one_to_one",
    )
    return aligned, forecast, manifest


def test_leave_one_gpu_out_uses_only_other_gpu_validation():
    aligned, forecasts, manifest = _fixture()
    summary, transfer = evaluate_cross_gpu_policy_transfer(
        aligned, forecasts, manifest, minimum_calibration_rows=3,
        minimum_recall=0.8, coverage=0.8,
    )
    assert set(transfer.heldout_gpu) == {"A", "B", "C"}
    assert (transfer.heldout_gpu_validation_rows_used == 0).all()
    assert (transfer.source_calibration_rows > 0).all()
    assert (transfer.source_threshold_selection_rows > 0).all()
    assert set(summary.signal) == {
        "reactive_fixed_threshold", "predictive_raw_fixed_threshold",
        "predictive_adjusted_fixed_threshold",
        "predictive_adjusted_cross_gpu_transferred",
    }
    assert not summary.safe_scale_down_identifiable.any()
    assert not summary.request_latency_or_slo_measured.any()


def test_heldout_gpu_validation_changes_do_not_change_its_transferred_policy():
    aligned, forecasts, manifest = _fixture()
    kwargs = dict(minimum_calibration_rows=3, minimum_recall=0.8, coverage=0.8)
    _, first = evaluate_cross_gpu_policy_transfer(
        aligned, forecasts, manifest, **kwargs
    )
    changed = forecasts.copy()
    changed.loc[
        (changed.gpu_type == "A") & (changed.target_time_s < 30 * 3600), "actual"
    ] = 99.0
    _, second = evaluate_cross_gpu_policy_transfer(
        aligned, changed, manifest, **kwargs
    )
    a_first = first[first.heldout_gpu == "A"].reset_index(drop=True)
    a_second = second[second.heldout_gpu == "A"].reset_index(drop=True)
    assert a_first.pooled_safety_margin.tolist() == a_second.pooled_safety_margin.tolist()
    assert a_first.selected_transferred_threshold_pct.tolist() == (
        a_second.selected_transferred_threshold_pct.tolist()
    )


def test_requires_multiple_gpu_types():
    aligned, forecasts, manifest = _fixture()
    one = aligned[aligned.gpu_type == "A"]
    one_manifest = manifest[manifest.gpu_type == "A"]
    one_forecast = forecasts[forecasts.gpu_type == "A"]
    with pytest.raises(ValueError, match="at least two"):
        evaluate_cross_gpu_policy_transfer(one, one_forecast, one_manifest)
