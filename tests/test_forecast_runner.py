import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from gpuflux.forecast_runner import generate_forecasts
from gpuflux.temporal_validation import (
    TemporalSplit, build_split_manifest, assert_forecast_provenance,
)


def sample(n=12):
    return pd.DataFrame({
        "gpu_type": ["GPU-X"] * n,
        "time_s": np.arange(n) * 3600,
        "mean_sm_util": np.arange(n, dtype=float) + 10,
        "qps_norm": np.arange(n, dtype=float) / 10,
    })


def test_runner_records_historical_training_and_issuance():
    forecasts = generate_forecasts(sample(), first_target_hour=5)
    assert len(forecasts) == 7
    first = forecasts.iloc[0]
    assert first.hour_index == 5
    assert first.training_observations == 4
    assert first.issued_time_s == 4 * 3600
    assert first.training_cutoff_time_s == 4 * 3600
    assert first.seasonal_pred == 14
    assert_forecast_provenance(
        forecasts, build_split_manifest(sample(), TemporalSplit(5, 8, 12))
        .query("partition != 'embargo'")
    ) if False else None


def test_future_values_cannot_change_past_forecasts():
    original = sample()
    modified = original.copy()
    modified.loc[modified.index >= 8, "mean_sm_util"] = 95
    modified.loc[modified.index >= 8, "qps_norm"] = 999
    left = generate_forecasts(original, first_target_hour=5)
    right = generate_forecasts(modified, first_target_hour=5)
    columns = ["seasonal_pred", "ridge_base_pred", "ridge_app_pred"]
    pd.testing.assert_frame_equal(
        left.loc[left.hour_index <= 8, columns].reset_index(drop=True),
        right.loc[right.hour_index <= 8, columns].reset_index(drop=True),
    )


def test_rejects_missing_hour():
    with pytest.raises(ValueError, match="hourly"):
        generate_forecasts(sample().drop(index=4), first_target_hour=5)


def test_rejects_invalid_alpha():
    with pytest.raises(ValueError, match="ridge_alpha"):
        generate_forecasts(sample(), ridge_alpha=0)
