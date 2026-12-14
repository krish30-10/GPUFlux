import numpy as np
import pandas as pd
import pytest

from gpuflux.telemetry_policy_bridge import build_telemetry_policy_advisory


def fixtures():
    aligned = pd.DataFrame([
        {"gpu_type": "A", "time_s": h * 3600, "allocated_gpu": 8.0,
         "mean_gpu_mem": 98.0, "mean_sm_util": value}
        for h, value in enumerate([10.0, 18.0, 20.0])
    ])
    detail = pd.DataFrame([
        {"gpu_type": "A", "forecast_model": "ridge_app_pred",
         "target_time_s": 3600, "issued_time_s": 0, "actual": 18.0,
         "raw_prediction": 14.0, "adjusted_prediction": 17.0,
         "safety_margin": 0.2},
        {"gpu_type": "A", "forecast_model": "ridge_app_pred",
         "target_time_s": 7200, "issued_time_s": 3600, "actual": 20.0,
         "raw_prediction": 16.0, "adjusted_prediction": 19.0,
         "safety_margin": 0.2},
    ])
    return aligned, detail


def test_joins_heldout_forecasts_and_emits_conservative_policy():
    aligned, detail = fixtures()
    rows, summary = build_telemetry_policy_advisory(aligned, detail)
    assert len(rows) == 2
    assert rows.observed_allocated_gpus.tolist() == [8.0, 8.0]
    assert rows.memory_guardrail_triggered.all()
    assert (rows.policy_action == "HOLD_ALLOCATION_AND_REVIEW_COMPUTE_CAPACITY").all()
    assert not rows.safe_scale_down_identifiable.any()
    assert set(summary.decision_signal) == {"raw", "margin_adjusted"}


def test_calibrated_margin_can_change_pressure_flag():
    aligned, detail = fixtures()
    rows, _ = build_telemetry_policy_advisory(aligned, detail)
    first = rows.iloc[0]
    assert not first.raw_high_compute_pressure
    assert first.adjusted_high_compute_pressure


def test_missing_resource_match_is_rejected():
    aligned, detail = fixtures()
    with pytest.raises(ValueError, match="match an observed resource row"):
        build_telemetry_policy_advisory(aligned, detail.iloc[:1].assign(target_time_s=99999))


def test_future_issue_timestamp_is_rejected():
    aligned, detail = fixtures()
    detail.loc[0, "issued_time_s"] = 7200
    with pytest.raises(ValueError, match="issue time must precede"):
        build_telemetry_policy_advisory(aligned, detail)


def test_invalid_memory_utilisation_is_rejected():
    aligned, detail = fixtures()
    aligned.loc[1, "mean_gpu_mem"] = 101.0
    with pytest.raises(ValueError, match="Memory utilisation"):
        build_telemetry_policy_advisory(aligned, detail)
