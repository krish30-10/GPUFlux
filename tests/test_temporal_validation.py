import pandas as pd
import pytest

from gpuflux.temporal_validation import (
    TemporalSplit, build_split_manifest, assert_forecast_provenance,
)


def sample():
    return pd.DataFrame(
        [{"gpu_type": gpu, "time_s": h * 3600, "mean_sm_util": 10.0}
         for gpu in ("A", "B") for h in range(12)]
    )


def test_manifest_boundaries_and_embargo():
    manifest = build_split_manifest(sample(), TemporalSplit(5, 8, 12))
    a = manifest[manifest.gpu_type == "A"]
    assert a.partition.tolist() == (
        ["train"] * 5 + ["embargo"] + ["validation"] * 2
        + ["embargo"] + ["test"] * 3
    )


def test_rejects_invalid_boundary():
    with pytest.raises(ValueError):
        TemporalSplit(5, 6, 12)


def test_rejects_missing_hour():
    data = sample().query("not (gpu_type == 'A' and time_s == 3600)")
    with pytest.raises(ValueError, match="expected"):
        build_split_manifest(data, TemporalSplit(5, 8, 12))


def test_rejects_misaligned_groups():
    data = sample()
    data.loc[(data.gpu_type == "B") & (data.time_s == 3600), "time_s"] = 999
    with pytest.raises(ValueError, match="irregular"):
        build_split_manifest(data, TemporalSplit(5, 8, 12))


def test_issue_time_required_and_checked():
    manifest = build_split_manifest(sample(), TemporalSplit(5, 8, 12))
    pred = pd.DataFrame({"gpu_type": ["A"], "target_time_s": [9 * 3600]})
    with pytest.raises(ValueError, match="issued_time_s"):
        assert_forecast_provenance(pred, manifest)
    pred["issued_time_s"] = 9 * 3600
    with pytest.raises(ValueError, match="precede"):
        assert_forecast_provenance(pred, manifest)
    pred["issued_time_s"] = 8 * 3600
    assert_forecast_provenance(pred, manifest)
    pred["target_time_s"] = 8 * 3600
    pred["issued_time_s"] = 7 * 3600
    with pytest.raises(ValueError, match="embargo"):
        assert_forecast_provenance(pred, manifest)
