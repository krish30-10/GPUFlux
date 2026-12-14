"""Milestone 40: causal real-trace replay of calibrated pressure decisions.

Input is the prepared hourly Alibaba MaaS aligned telemetry CSV. The output is
a held-out audit of reactive versus predictive pressure signals. It does not
simulate GPU-count changes or claim production scheduling gains.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.forecast_runner import generate_forecasts
from gpuflux.telemetry_margin import calibrate_telemetry_margins
from gpuflux.telemetry_replay_evaluation import build_causal_telemetry_replay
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
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--minimum-calibration-rows", type=int, default=8)
    parser.add_argument("--sm-pressure-threshold", type=float, default=15.0)
    parser.add_argument("--memory-guardrail", type=float, default=95.0)
    args = parser.parse_args()

    aligned = pd.read_csv(args.aligned)
    manifest = build_split_manifest(
        aligned,
        TemporalSplit(
            args.train_end, args.validation_end, args.test_end, args.gap_hours
        ),
    )
    forecasts = generate_forecasts(
        aligned, first_target_hour=args.first_target_hour
    )
    partitions = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"}
    )
    forecasts = forecasts.merge(
        partitions, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one"
    )
    forecasts = forecasts[
        forecasts.partition.isin(["validation", "test"])
    ].drop(columns=["partition"])

    calibration, test_detail = calibrate_telemetry_margins(
        forecasts, manifest,
        coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows,
    )
    replay, summary = build_causal_telemetry_replay(
        aligned, test_detail,
        sm_pressure_threshold_pct=args.sm_pressure_threshold,
        memory_guardrail_pct=args.memory_guardrail,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "manifest": (manifest, "gpuflux_m40_temporal_manifest.csv"),
        "forecasts": (forecasts, "gpuflux_m40_forecasts.csv"),
        "calibration": (calibration, "gpuflux_m40_margin_calibration.csv"),
        "test_detail": (test_detail, "gpuflux_m40_forecast_test_detail.csv"),
        "replay": (replay, "gpuflux_m40_causal_replay.csv"),
        "summary": (summary, "gpuflux_m40_policy_signal_summary.csv"),
    }
    for label, (frame, filename) in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved {label}: {path}")

    print("\nMILESTONE 40 — CAUSAL REAL-TRACE POLICY SIGNAL REPLAY")
    print(summary.to_string(index=False))
    print("\nEvidence boundary:")
    print("- Decisions use issue-time telemetry and validation-only margins.")
    print("- Target-time telemetry is used only for retrospective scoring.")
    print("- No GPU-count change, physical savings, request latency, or SLO is inferred.")


if __name__ == "__main__":
    main()
