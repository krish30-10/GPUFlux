"""Audit the five CSVs emitted by evaluate_final_2026_validation.py.

Usage:
  python experiments/audit_final_2026_outputs.py --input-dir /kaggle/working

This checks row-level consistency and arithmetic; it cannot validate the
counterfactual assumptions or turn proxy outputs into physical GPU savings.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


FILES = {
    "detail": "gpuflux_final_2026_policy_detail.csv",
    "summary": "gpuflux_final_2026_policy_summary.csv",
    "forecast": "gpuflux_final_2026_forecast_summary.csv",
    "calibration": "gpuflux_final_2026_margin_calibration.csv",
    "manifest": "gpuflux_final_2026_temporal_manifest.csv",
}
POLICIES = {"static", "reactive", "predictive"}


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def audit(input_dir: Path) -> dict:
    frames = {}
    for key, filename in FILES.items():
        path = input_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        frames[key] = pd.read_csv(path)

    detail, summary = frames["detail"], frames["summary"]
    forecast, calibration, manifest = (
        frames["forecast"], frames["calibration"], frames["manifest"]
    )
    for column in ("gpu_type", "policy", "time_s", "allocated_gpus",
                   "capacity_metric_kind"):
        require(column in detail, f"detail missing {column}")
    require({"gpu_type", "policy", "steps", "allocated_gpu_hours_proxy",
             "capacity_time_change_vs_static_pct",
             "observed_allocated_gpu_hours"} <= set(summary.columns),
            "summary is missing required columns")
    require({"gpu_type", "forecast_model", "test_rows", "raw_mae",
             "adjusted_mae", "empirical_coverage"} <= set(forecast.columns),
            "forecast summary is missing required columns")
    require({"gpu_type", "forecast_model", "selected_for_policy",
             "safety_margin", "calibration_rows"} <= set(calibration.columns),
            "calibration is missing required columns")
    require({"gpu_type", "time_s", "hour_index", "partition"} <= set(manifest.columns),
            "manifest is missing required columns")

    gpus = sorted(detail.gpu_type.unique())
    require(len(gpus) == 3, f"expected 3 GPU types, found {len(gpus)}")
    require(set(detail.capacity_metric_kind) == {"counterfactual_capacity_proxy"},
            "detail contains an unexpected metric-kind label")
    require(set(detail.policy) == POLICIES, "detail must contain exactly three policies")
    require(len(summary) == len(gpus) * 3, "summary should have 3 policy rows per GPU")
    require(len(detail) == len(gpus) * 47 * 3,
            f"expected {len(gpus) * 47 * 3} detail rows, found {len(detail)}")
    require(len(manifest) == len(gpus) * 168,
            f"expected {len(gpus) * 168} manifest rows, found {len(manifest)}")

    expected_partition_counts = {
        "train": 96, "validation": 23, "test": 47, "embargo": 2
    }
    for gpu in gpus:
        mg = manifest[manifest.gpu_type == gpu]
        require(len(mg) == 168, f"{gpu}: manifest does not have 168 rows")
        counts = mg.partition.value_counts().to_dict()
        require(counts == expected_partition_counts,
                f"{gpu}: unexpected temporal partition counts {counts}")
        require(mg.time_s.is_monotonic_increasing, f"{gpu}: manifest not chronological")

        gd = detail[detail.gpu_type == gpu]
        timestamp_sets = []
        for policy in sorted(POLICIES):
            gp = gd[gd.policy == policy].sort_values("time_s")
            require(len(gp) == 47, f"{gpu}/{policy}: expected 47 detail rows")
            require(not gp.time_s.duplicated().any(), f"{gpu}/{policy}: duplicate times")
            timestamp_sets.append(tuple(gp.time_s.astype(float)))
            calc_gpu_hours = float(gp.allocated_gpus.sum())
            sr = summary[(summary.gpu_type == gpu) & (summary.policy == policy)]
            require(len(sr) == 1, f"{gpu}/{policy}: expected one summary row")
            reported = float(sr.iloc[0].allocated_gpu_hours_proxy)
            require(np.isclose(calc_gpu_hours, reported),
                    f"{gpu}/{policy}: detail/summary GPU-hour proxy mismatch")
            require(int(sr.iloc[0].steps) == 47,
                    f"{gpu}/{policy}: summary step count mismatch")
        require(len(set(timestamp_sets)) == 1,
                f"{gpu}: policies were not evaluated on identical timestamps")

        sg = summary[summary.gpu_type == gpu].set_index("policy")
        static_hours = float(sg.loc["static", "allocated_gpu_hours_proxy"])
        require(static_hours > 0, f"{gpu}: static proxy must be positive")
        for policy in POLICIES:
            expected_change = 100 * (
                float(sg.loc[policy, "allocated_gpu_hours_proxy"]) / static_hours - 1
            )
            reported_change = float(
                sg.loc[policy, "capacity_time_change_vs_static_pct"]
            )
            require(np.isclose(expected_change, reported_change, atol=1e-6),
                    f"{gpu}/{policy}: capacity change percentage mismatch")
        observed = sg.observed_allocated_gpu_hours.to_numpy(float)
        require(np.allclose(observed, observed[0]),
                f"{gpu}: observed GPU-hours context differs across policies")

    require(len(calibration) == len(gpus) * 3,
            "expected one calibration row per GPU/model")
    selected_counts = calibration.groupby("gpu_type").selected_for_policy.sum()
    require((selected_counts == 1).all(),
            "exactly one forecast model must be selected per GPU")
    require((calibration.safety_margin >= 0).all(),
            "safety margins must be nonnegative")
    require((calibration.calibration_rows >= 8).all(),
            "calibration rows below configured minimum")

    require(len(forecast) == len(gpus) * 3,
            "expected held-out forecast summary for every GPU/model")
    require((forecast.test_rows == 47).all(),
            "forecast summaries must each contain 47 test rows")
    require(forecast.empirical_coverage.between(0, 1).all(),
            "forecast coverage outside [0,1]")

    return {
        "gpu_types": gpus,
        "detail_rows": len(detail),
        "summary_rows": len(summary),
        "forecast_summary_rows": len(forecast),
        "calibration_rows": len(calibration),
        "manifest_rows": len(manifest),
        "gpu_hours_proxy_totals": summary.groupby("policy")
            .allocated_gpu_hours_proxy.sum().to_dict(),
        "capacity_change_vs_static_pct": summary.groupby("policy")
            .apply(lambda x: 100 * (
                x.allocated_gpu_hours_proxy.sum()
                / summary[summary.policy == "static"].allocated_gpu_hours_proxy.sum() - 1
            ), include_groups=False).to_dict(),
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    result = audit(args.input_dir)
    print("GPUFLUX FINAL 2026 OUTPUT AUDIT")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
