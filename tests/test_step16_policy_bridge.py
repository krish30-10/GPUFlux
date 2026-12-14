import pandas as pd
import pytest

from gpuflux.policies import PolicyConfig
from gpuflux.step16_policy_bridge import evaluate_step16


def example():
    times = [i * 3600 for i in range(7)]
    aligned = pd.DataFrame({
        "gpu_type": ["GPU-X"] * 7,
        "time_s": times,
        "mean_sm_util": [20, 20, 90, 90, 20, 20, 20],
    })
    predictions = pd.DataFrame({
        "gpu_type": ["GPU-X"] * 5,
        "target": ["mean_sm_util"] * 5,
        "time_s_or_hour": times[2:],
        "actual": [90, 90, 20, 20, 20],
        "seasonal_pred": [20, 20, 90, 90, 20],
        "ridge_base_pred": [20, 90, 90, 20, 20],
        "ridge_app_pred": [90, 90, 20, 20, 20],
    })
    return aligned, predictions, PolicyConfig(2, 10, 6)


def test_bridge_uses_only_evaluation_steps():
    aligned, predictions, config = example()
    detail, summary = evaluate_step16(aligned, predictions, config=config)
    assert len(detail) == 15
    assert set(detail["time_s"]) == set(predictions["time_s_or_hour"])
    assert set(summary["policy"]) == {"static", "reactive", "predictive"}
    assert summary.loc[summary.policy == "static", "allocated_gpu_hours_proxy"].iloc[0] == 30


def test_bridge_rejects_mismatched_actuals():
    aligned, predictions, config = example()
    predictions.loc[0, "actual"] = 0
    with pytest.raises(ValueError, match="disagree"):
        evaluate_step16(aligned, predictions, config=config)


def test_bridge_rejects_unknown_model():
    aligned, predictions, config = example()
    with pytest.raises(ValueError, match="Unknown model"):
        evaluate_step16(aligned, predictions, config=config, model="future_oracle")
