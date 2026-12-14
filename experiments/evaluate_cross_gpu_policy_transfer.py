"""Milestone 42: leave-one-GPU-out policy transfer on Alibaba telemetry."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.forecast_runner import generate_forecasts
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest
from gpuflux.cross_gpu_policy_transfer import evaluate_cross_gpu_policy_transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--train-end", type=int, default=96)
    parser.add_argument("--validation-end", type=int, default=120)
    parser.add_argument("--test-end", type=int, default=168)
    parser.add_argument("--gap-hours", type=int, default=1)
    parser.add_argument("--first-target-hour", type=int, default=48)
    parser.add_argument("--pressure-threshold", type=float, default=15.0)
    parser.add_argument("--minimum-recall", type=float, default=0.90)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--minimum-calibration-rows", type=int, default=8)
    args = parser.parse_args()

    aligned = pd.read_csv(args.aligned)
    manifest = build_split_manifest(
        aligned,
        TemporalSplit(args.train_end, args.validation_end, args.test_end, args.gap_hours),
    )
    forecasts = generate_forecasts(aligned, first_target_hour=args.first_target_hour)
    eligible = manifest.loc[
        manifest.partition.isin(["validation", "test"]),
        ["gpu_type", "time_s", "partition"],
    ].rename(columns={"time_s": "target_time_s"})
    forecasts = forecasts.merge(
        eligible, on=["gpu_type", "target_time_s"],
        how="inner", validate="one_to_one"
    ).drop(columns=["partition"])

    summary, transfer = evaluate_cross_gpu_policy_transfer(
        aligned, forecasts, manifest,
        pressure_threshold_pct=args.pressure_threshold,
        minimum_recall=args.minimum_recall,
        coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": (summary, "gpuflux_m42_cross_gpu_test_summary.csv"),
        "transfer": (transfer, "gpuflux_m42_transfer_selection.csv"),
        "manifest": (manifest, "gpuflux_m42_temporal_manifest.csv"),
        "forecasts": (forecasts, "gpuflux_m42_forecasts.csv"),
    }
    for label, (data, filename) in outputs.items():
        path = args.output_dir / filename
        data.to_csv(path, index=False)
        print(f"Saved {label}: {path}")
    print("\nMILESTONE 42 — LEAVE-ONE-GPU-OUT POLICY TRANSFER")
    print(summary.to_string(index=False))
    print("\nTRANSFER SELECTION — SOURCE GPU VALIDATION ONLY")
    print(transfer.to_string(index=False))
    print("\nEvidence boundary: no GPU-count changes, physical savings, request latency, or SLO inferred.")


if __name__ == "__main__":
    main()
