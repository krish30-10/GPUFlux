import numpy as np
import pandas as pd
import pytest

from gpuflux.final_2026_validation import evaluate_final_2026_trace
from gpuflux.temporal_validation import TemporalSplit


def _aligned():
    rows = []
    for gpu_index, gpu in enumerate(("gpu-a", "gpu-b")):
        for hour in range(168):
            sm = 12.0 + 8.0 * np.sin((hour + gpu_index * 2) * 2 * np.pi / 24)
            rows.append({
                "gpu_type": gpu,
                "time_s": hour * 3600,
                "mean_sm_util": float(np.clip(sm, 0, 100)),
                "qps_norm": float(0.5 + max(sm, 0) / 30),
                "allocated_gpu": 4 + (hour % 3 == 0),
                "mean_gpu_mem": 55.0 + (hour % 5),
            })
    return pd.DataFrame(rows)


def test_final_validation_uses_common_heldout_window_and_proxy_labels():
    detail, summary, forecast_summary, calibration, manifest = evaluate_final_2026_trace(
        _aligned(), minimum_calibration_rows=8
    )
    assert set(summary.policy) == {"static", "reactive", "predictive"}
    assert summary.groupby("gpu_type").test_observations.nunique().eq(1).all()
    assert summary.test_observations.eq(47).all()
    assert not summary.physical_gpu_savings_measured.any()
    assert not summary.request_latency_measured.any()
    assert set(detail.capacity_metric_kind) == {"counterfactual_capacity_proxy"}
    assert set(manifest.partition) == {"train", "validation", "test", "embargo"}
    assert not forecast_summary.empty
    assert calibration.selected_for_policy.any()


def test_reference_capacity_does_not_use_test_allocation():
    original = _aligned()
    _, first, _, _, _ = evaluate_final_2026_trace(original)
    changed = original.copy()
    changed.loc[changed.time_s >= 121 * 3600, "allocated_gpu"] = 999
    _, second, _, _, _ = evaluate_final_2026_trace(changed)
    first_ref = first[["gpu_type", "reference_gpus_from_train_validation"]]
    second_ref = second[["gpu_type", "reference_gpus_from_train_validation"]]
    pd.testing.assert_frame_equal(first_ref, second_ref)


def test_rejects_missing_allocation_and_bad_split():
    frame = _aligned().drop(columns=["allocated_gpu"])
    with pytest.raises(ValueError, match="allocated_gpu"):
        evaluate_final_2026_trace(frame)
    with pytest.raises(ValueError):
        evaluate_final_2026_trace(_aligned(), split=TemporalSplit(20, 30, 40, 1))
