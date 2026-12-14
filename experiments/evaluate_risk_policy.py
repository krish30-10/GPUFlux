"""Run Milestone 34: select risk policies on validation and score once on test."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.forecast_runner import generate_forecasts
from gpuflux.risk_policy import (
    evaluate_risk_policy_on_test, select_risk_calibrated_policy,
)
from gpuflux.telemetry_margin import calibrate_telemetry_margins
from gpuflux.temporal_validation import TemporalSplit, build_split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--train-end", type=int, default=96)
    parser.add_argument("--validation-end", type=int, default=120)
    parser.add_argument("--test-end", type=int, default=168)
    parser.add_argument("--gap-hours", type=int, default=1)
    parser.add_argument("--first-target-hour", type=int, default=48)
    parser.add_argument("--minimum-recall", type=float, default=0.90)
    parser.add_argument("--maximum-false-positive-rate", type=float, default=0.15)
    parser.add_argument("--minimum-validation-rows", type=int, default=12)
    parser.add_argument("--fixed-threshold", type=float, default=15.0)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--minimum-calibration-rows", type=int, default=8)
    args = parser.parse_args()

    aligned = pd.read_csv(args.aligned)
    manifest = build_split_manifest(aligned, TemporalSplit(
        args.train_end, args.validation_end, args.test_end, args.gap_hours))
    forecasts = generate_forecasts(aligned, first_target_hour=args.first_target_hour)
    partitions = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"})
    forecasts = forecasts.merge(
        partitions, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one")
    forecasts = forecasts[forecasts.partition.isin(["validation", "test"])].drop(
        columns=["partition"])

    # Legacy validation-only margins are retained as a baseline, not retuned.
    legacy_margins, _ = calibrate_telemetry_margins(
        forecasts, manifest, coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows)
    selected = select_risk_calibrated_policy(
        forecasts, manifest,
        minimum_recall=args.minimum_recall,
        maximum_false_positive_rate=args.maximum_false_positive_rate,
        minimum_validation_rows=args.minimum_validation_rows,
    )
    detail, summary = evaluate_risk_policy_on_test(
        forecasts, manifest, selected,
        fixed_threshold_pct=args.fixed_threshold,
        legacy_margins=legacy_margins,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "manifest": (manifest, "gpuflux_m34_temporal_manifest.csv"),
        "forecasts": (forecasts, "gpuflux_m34_forecasts.csv"),
        "legacy_margins": (legacy_margins, "gpuflux_m34_legacy_margin_baseline.csv"),
        "selection": (selected, "gpuflux_m34_validation_selection.csv"),
        "detail": (detail, "gpuflux_m34_test_policy_detail.csv"),
        "summary": (summary, "gpuflux_m34_test_policy_summary.csv"),
    }
    for label, (frame, filename) in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved {label}: {path}")

    print("\nVALIDATION-ONLY POLICY SELECTION")
    print(selected.to_string(index=False))
    print("\nUNTOUCHED HELD-OUT TEST COMPARISON")
    print(summary.to_string(index=False))
    print("\nInterpretation: pressure-review classification only; no GPU-count change,")
    print("memory-safe removal, throughput, latency, SLO, or cost claim is inferred.")


if __name__ == "__main__":
    main()
