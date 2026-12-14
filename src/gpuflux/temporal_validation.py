"""Chronological, group-consistent split manifests for future independent validation.

A split manifest is not a forecasting experiment. The final test partition
must remain untouched until model selection is frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train_end: int
    validation_end: int
    test_end: int
    gap_hours: int = 1

    def __post_init__(self):
        if not (0 < self.train_end < self.validation_end < self.test_end):
            raise ValueError("Require 0 < train_end < validation_end < test_end")
        if self.gap_hours < 1:
            raise ValueError("gap_hours must be >= 1 for one-hour-ahead forecasts")
        if self.train_end + self.gap_hours >= self.validation_end:
            raise ValueError("Insufficient validation window after embargo")
        if self.validation_end + self.gap_hours >= self.test_end:
            raise ValueError("Insufficient test window after embargo")


def build_split_manifest(
    aligned: pd.DataFrame, split: TemporalSplit, *, cadence_s: int = 3600
) -> pd.DataFrame:
    """Label full-hour observations; enforce shared timestamps and regular cadence.

    Boundaries are exclusive: [0,train_end), [train_end+gap,validation_end),
    [validation_end+gap,test_end). Embargo rows are explicitly labelled.
    """
    required = {"gpu_type", "time_s", "mean_sm_util"}
    if required - set(aligned.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(aligned.columns))}")
    if aligned.empty or aligned[["gpu_type", "time_s", "mean_sm_util"]].isna().any().any():
        raise ValueError("Empty data or null required values")
    if aligned.duplicated(["gpu_type", "time_s"]).any():
        raise ValueError("Duplicate GPU/time rows")
    groups = []
    reference_times = None
    for gpu, group in aligned.groupby("gpu_type", sort=True):
        group = group.sort_values("time_s").copy()
        times = pd.to_numeric(group["time_s"], errors="raise").to_numpy()
        if len(times) != split.test_end:
            raise ValueError(f"{gpu}: expected {split.test_end} hours, got {len(times)}")
        if not ((times[1:] - times[:-1]) == cadence_s).all():
            raise ValueError(f"{gpu}: irregular hourly cadence")
        if reference_times is not None and not (times == reference_times).all():
            raise ValueError("GPU groups have different hourly timestamps")
        reference_times = times.copy()
        group["hour_index"] = range(len(group))
        idx = group["hour_index"]
        group["partition"] = "embargo"
        group.loc[idx < split.train_end, "partition"] = "train"
        group.loc[(idx >= split.train_end + split.gap_hours)
                  & (idx < split.validation_end), "partition"] = "validation"
        group.loc[(idx >= split.validation_end + split.gap_hours)
                  & (idx < split.test_end), "partition"] = "test"
        groups.append(group[["gpu_type", "time_s", "hour_index", "partition"]])
    return pd.concat(groups, ignore_index=True)


def assert_forecast_provenance(predictions: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Require explicit issue timestamps before treating predictions as prospective."""
    required = {"gpu_type", "target_time_s", "issued_time_s"}
    if required - set(predictions):
        raise ValueError("Forecasts must contain gpu_type, target_time_s, issued_time_s")
    if predictions.duplicated(["gpu_type", "target_time_s"]).any():
        raise ValueError("Duplicate forecast targets")
    indexed = manifest.rename(columns={"time_s": "target_time_s"})
    merged = predictions.merge(
        indexed[["gpu_type", "target_time_s", "partition"]],
        on=["gpu_type", "target_time_s"], how="left", validate="one_to_one"
    )
    if merged["partition"].isna().any():
        raise ValueError("Forecast target outside manifest")
    if not (pd.to_numeric(merged["issued_time_s"])
            < pd.to_numeric(merged["target_time_s"])).all():
        raise ValueError("Forecast issue time must precede target time")
    if (merged["partition"] == "embargo").any():
        raise ValueError("Do not score embargo targets")
