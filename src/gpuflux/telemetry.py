"""Ingest and replay observed Alibaba MaaS GPU telemetry.

This module deliberately operates on observed telemetry intervals. It does not
reconstruct inference requests or infer request latency, queueing, or SLOs.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"instance_id", "time_s", "gpu_count", "sm_util"}
OPTIONAL_METRICS = ("sm_util", "gpu_mem_util", "cpu_usage", "mem_usage")


def build_telemetry_profile(
    records: pd.DataFrame,
    *,
    gpu_type: str | None = None,
) -> pd.DataFrame:
    """Aggregate instance-level telemetry into chronological observations.

    Rows without a known positive GPU allocation are excluded. Missing metric
    values are retained as missing and reflected in per-metric valid counts.
    No timestamps are interpolated, resampled, or forward-filled.

    The source's official row key is (instance_id, time_s, cluster_id,
    gpu_count) when cluster_id is available.
    """
    if not isinstance(records, pd.DataFrame):
        raise TypeError("records must be a pandas DataFrame")

    missing = REQUIRED_COLUMNS.difference(records.columns)
    if missing:
        raise ValueError(f"Missing required telemetry columns: {sorted(missing)}")

    frame = records.copy()

    if gpu_type is not None:
        if "gpu_type" not in frame.columns:
            raise ValueError("gpu_type filter requested but column is absent")
        frame = frame.loc[frame["gpu_type"] == gpu_type].copy()

    key_columns = ["instance_id", "time_s"]
    if "cluster_id" in frame.columns:
        key_columns.append("cluster_id")
    key_columns.append("gpu_count")

    if frame.duplicated(key_columns).any():
        duplicate_count = int(frame.duplicated(key_columns).sum())
        raise ValueError(
            f"Found {duplicate_count} duplicate rows for source key "
            f"{tuple(key_columns)}; resolve duplicates explicitly before replay"
        )

    frame["time_s"] = pd.to_numeric(frame["time_s"], errors="coerce")
    frame["gpu_count"] = pd.to_numeric(frame["gpu_count"], errors="coerce")
    frame = frame.loc[
        frame["time_s"].notna()
        & frame["gpu_count"].notna()
        & (frame["gpu_count"] > 0)
    ].copy()

    if frame.empty:
        raise ValueError("No rows with valid timestamps and GPU allocations")

    for metric in OPTIONAL_METRICS:
        if metric in frame.columns:
            frame[metric] = pd.to_numeric(frame[metric], errors="coerce")

    origin = float(frame["time_s"].min())
    rows = []

    for timestamp, group in frame.groupby("time_s", sort=True):
        row = {
            "time_s": float(timestamp),
            "elapsed_hours": (float(timestamp) - origin) / 3600.0,
            "active_instances": int(group["instance_id"].nunique()),
            "allocated_gpus": float(group["gpu_count"].sum()),
            "allocation_records": int(len(group)),
        }

        for metric in OPTIONAL_METRICS:
            if metric not in group.columns:
                continue
            values = group[metric].dropna()
            row[f"valid_{metric}_observations"] = int(values.size)
            row[f"mean_{metric}"] = (
                float(values.mean()) if not values.empty else np.nan
            )
            if metric == "sm_util" and not values.empty:
                row["median_sm_util"] = float(values.median())
                row["p95_sm_util"] = float(values.quantile(0.95))

        rows.append(row)

    profile = pd.DataFrame(rows).sort_values("time_s").reset_index(drop=True)
    if profile["time_s"].duplicated().any():
        raise AssertionError("Aggregated profile must have unique timestamps")
    return profile


def iter_telemetry_replay(profile: pd.DataFrame) -> Iterator[dict]:
    """Yield observed telemetry intervals in timestamp order.

    Each yielded item is a plain dictionary corresponding to one source
    observation. This is a replay iterator, not a counterfactual simulator.
    """
    required = {"time_s", "elapsed_hours", "active_instances", "allocated_gpus"}
    missing = required.difference(profile.columns)
    if missing:
        raise ValueError(f"Profile is missing replay columns: {sorted(missing)}")

    ordered = profile.sort_values("time_s")
    if ordered["time_s"].duplicated().any():
        raise ValueError("Replay profile timestamps must be unique")

    previous = None
    for record in ordered.to_dict("records"):
        timestamp = float(record["time_s"])
        if previous is not None and timestamp <= previous:
            raise ValueError("Replay timestamps must be strictly increasing")
        previous = timestamp
        yield record


def describe_telemetry_profile(profile: pd.DataFrame) -> dict:
    """Return coverage and cadence diagnostics without filling data gaps."""
    if profile.empty:
        raise ValueError("profile must not be empty")
    if "time_s" not in profile.columns:
        raise ValueError("profile must contain time_s")

    timestamps = np.sort(profile["time_s"].astype(float).to_numpy())
    intervals = np.diff(timestamps)

    return {
        "observations": int(len(timestamps)),
        "start_time_s": float(timestamps[0]),
        "end_time_s": float(timestamps[-1]),
        "coverage_hours_between_observations": float(
            (timestamps[-1] - timestamps[0]) / 3600.0
        ),
        "median_interval_seconds": (
            float(np.median(intervals)) if len(intervals) else None
        ),
        "minimum_interval_seconds": (
            float(np.min(intervals)) if len(intervals) else None
        ),
        "maximum_interval_seconds": (
            float(np.max(intervals)) if len(intervals) else None
        ),
        "irregular_intervals": (
            int(np.sum(~np.isclose(intervals, np.median(intervals))))
            if len(intervals)
            else 0
        ),
    }
