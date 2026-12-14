import pandas as pd
import pytest

from gpuflux.policies import PolicyConfig
from gpuflux.policy_evaluation import evaluate_policy_replay


def fixtures():
    observed = pd.DataFrame({
        "time_s": [0, 3600, 7200, 10800, 14400],
        "mean_sm_util": [20, 20, 90, 90, 20],
    })
    forecasts = pd.DataFrame({
        "time_s": [3600, 7200, 10800, 14400],
        "issued_time_s": [0, 3600, 7200, 10800],
        "prediction": [20, 90, 90, 20],
    })
    cfg = PolicyConfig(2, 10, 6, target_sm_fraction=0.6)
    return observed, forecasts, cfg


def test_policy_comparison_summary_and_detail():
    observed, forecasts, cfg = fixtures()
    detail, summary = evaluate_policy_replay(observed, forecasts, cfg)
    assert len(detail) == 15
    assert set(summary.policy) == {"static", "reactive", "predictive"}
    static = summary.set_index("policy").loc["static"]
    assert static["allocated_gpu_hours_proxy"] == 30
    assert static["capacity_time_change_vs_static_pct"] == 0
    assert "latency" not in detail.columns


def test_missing_issue_time_rejected():
    observed, forecasts, cfg = fixtures()
    with pytest.raises(ValueError, match="issued_time_s"):
        evaluate_policy_replay(observed, forecasts.drop(columns=["issued_time_s"]), cfg)


def test_future_issued_forecast_rejected():
    observed, forecasts, cfg = fixtures()
    forecasts.loc[0, "issued_time_s"] = 1
    with pytest.raises(ValueError, match="unavailable"):
        evaluate_policy_replay(observed, forecasts, cfg)


def test_duplicate_target_rejected():
    observed, forecasts, cfg = fixtures()
    forecasts.loc[1, "time_s"] = 3600
    with pytest.raises(ValueError, match="Duplicate forecast"):
        evaluate_policy_replay(observed, forecasts, cfg)
