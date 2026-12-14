"""Milestone 41: validation-tuned false-positive-aware pressure policy.

Calibration and threshold selection use separate chronological validation
subsets. The held-out test partition is used only once for final comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.forecast_runner import generate_forecasts
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest
from gpuflux.false_positive_aware_policy import evaluate_false_positive_aware_policy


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
    forecasts = generate_forecasts(
        aligned, first_target_hour=args.first_target_hour
    )
    partition = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"}
    )
    forecasts = forecasts.merge(
        partition, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one"
    )
    forecasts = forecasts[
        forecasts.partition.isin(["validation", "test"])
    ].drop(columns=["partition"])

    summary, selection, test_detail = evaluate_false_positive_aware_policy(
        aligned, forecasts, manifest,
        pressure_threshold_pct=args.pressure_threshold,
        minimum_recall=args.minimum_recall,
        coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": (summary, "gpuflux_m41_policy_test_summary.csv"),
        "selection": (selection, "gpuflux_m41_validation_threshold_selection.csv"),
        "test_detail": (test_detail, "gpuflux_m41_test_observations.csv"),
        "manifest": (manifest, "gpuflux_m41_temporal_manifest.csv"),
        "forecasts": (forecasts, "gpuflux_m41_forecasts.csv"),
    }
    for label, (frame, filename) in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved {label}: {path}")

    print("\nMILESTONE 41 — FALSE-POSITIVE-AWARE HELD-OUT POLICY EVALUATION")
    print(summary.to_string(index=False))
    print("\nVALIDATION-ONLY THRESHOLD SELECTION")
    print(selection.to_string(index=False))
    print("\nEvidence boundary: no GPU-count changes, physical savings, request latency, or SLO inferred.")


if __name__ == "__main__":
    main()
