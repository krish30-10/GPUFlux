import pandas as pd
import pytest

from gpuflux.telemetry_replay_evaluation import build_causal_telemetry_replay


def _frames():
    aligned = pd.DataFrame([
        {"gpu_type": "A", "time_s": 0, "allocated_gpu": 10,
         "mean_gpu_mem": 96.0, "mean_sm_util": 5.0},
        {"gpu_type": "A", "time_s": 3600, "allocated_gpu": 10,
         "mean_gpu_mem": 97.0, "mean_sm_util": 30.0},
        {"gpu_type": "A", "time_s": 7200, "allocated_gpu": 10,
         "mean_gpu_mem": 90.0, "mean_sm_util": 10.0},
    ])
    test = pd.DataFrame([
        {"gpu_type": "A", "forecast_model": "ridge_app_pred",
         "target_time_s": 3600.0, "issued_time_s": 0.0, "actual": 30.0,
         "raw_prediction": 20.0, "adjusted_prediction": 25.0,
         "safety_margin": 0.25},
        {"gpu_type": "A", "forecast_model": "ridge_app_pred",
         "target_time_s": 7200.0, "issued_time_s": 3600.0, "actual": 10.0,
         "raw_prediction": 12.0, "adjusted_prediction": 15.0,
         "safety_margin": 0.25},
    ])
    return aligned, test


def test_decisions_use_issue_time_not_target_time_memory_or_sm():
    aligned, test = _frames()
    replay, summary = build_causal_telemetry_replay(aligned, test)
    first = replay.iloc[0]
    assert not bool(first["reactive_high_pressure"])
    assert first["issue_memory_guardrail_triggered"] is True
    assert first["target_memory_guardrail_observed"] is True
    assert first["actual_target_high_pressure"] is True
    assert first["safe_scale_down_identifiable"] is False
    assert first["allocation_action"] == "NO_GPU_COUNT_CHANGE_INFERRED"
    assert set(summary["signal"]) == {
        "reactive", "predictive_raw", "predictive_margin_adjusted"
    }


def test_target_memory_is_not_used_as_decision_time_guardrail():
    aligned, test = _frames()
    replay, _ = build_causal_telemetry_replay(aligned, test)
    second = replay.iloc[1]
    assert second["issue_memory_guardrail_triggered"] is True
    assert second["target_memory_guardrail_observed"] is False


def test_rejects_missing_issue_time_observation():
    aligned, test = _frames()
    test.loc[0, "issued_time_s"] = -3600.0
    with pytest.raises(ValueError, match="match finite observed telemetry"):
        build_causal_telemetry_replay(aligned, test)
