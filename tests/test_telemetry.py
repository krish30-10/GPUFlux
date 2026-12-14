import pandas as pd
import pytest

from gpuflux.telemetry import (
    build_telemetry_profile,
    describe_telemetry_profile,
    iter_telemetry_replay,
)


def sample_records():
    return pd.DataFrame(
        [
            {
                "instance_id": "i-1", "time_s": 100, "cluster_id": "c-1",
                "gpu_count": 1, "gpu_type": "type-c", "sm_util": 20.0,
                "gpu_mem_util": 90.0, "cpu_usage": 0.5, "mem_usage": 10.0,
            },
            {
                "instance_id": "i-2", "time_s": 100, "cluster_id": "c-1",
                "gpu_count": 1, "gpu_type": "type-c", "sm_util": 40.0,
                "gpu_mem_util": 80.0, "cpu_usage": 0.7, "mem_usage": 12.0,
            },
            {
                "instance_id": "i-1", "time_s": 400, "cluster_id": "c-1",
                "gpu_count": 1, "gpu_type": "type-c", "sm_util": 30.0,
                "gpu_mem_util": None, "cpu_usage": 0.6, "mem_usage": 11.0,
            },
            {
                "instance_id": "i-3", "time_s": 400, "cluster_id": "c-1",
                "gpu_count": None, "gpu_type": "type-b", "sm_util": 99.0,
                "gpu_mem_util": 99.0, "cpu_usage": 0.9, "mem_usage": 20.0,
            },
        ]
    )


def test_build_profile_aggregates_observed_gpu_rows_without_filling_gaps():
    profile = build_telemetry_profile(sample_records())

    assert len(profile) == 2
    assert profile["time_s"].tolist() == [100.0, 400.0]
    assert profile["active_instances"].tolist() == [2, 1]
    assert profile["allocated_gpus"].tolist() == [2.0, 1.0]
    assert profile.loc[0, "mean_sm_util"] == 30.0
    assert profile.loc[0, "median_sm_util"] == 30.0
    assert profile.loc[0, "p95_sm_util"] == pytest.approx(39.0)
    assert pd.isna(profile.loc[1, "mean_gpu_mem_util"])


def test_gpu_type_filter_is_applied_before_aggregation():
    profile = build_telemetry_profile(sample_records(), gpu_type="type-c")
    assert profile["active_instances"].tolist() == [2, 1]


def test_duplicate_official_source_key_is_rejected():
    records = sample_records()
    records = pd.concat([records, records.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate rows"):
        build_telemetry_profile(records)


def test_replay_is_chronological_and_preserves_observations():
    profile = build_telemetry_profile(sample_records())
    replay = list(iter_telemetry_replay(profile.iloc[::-1]))
    assert [item["time_s"] for item in replay] == [100.0, 400.0]
    assert replay[1]["active_instances"] == 1


def test_profile_diagnostics_report_real_sampling_gaps():
    profile = build_telemetry_profile(sample_records())
    diagnostics = describe_telemetry_profile(profile)
    assert diagnostics["observations"] == 2
    assert diagnostics["median_interval_seconds"] == 300.0
    assert diagnostics["irregular_intervals"] == 0
