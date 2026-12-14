"""Milestone 33: connect calibrated telemetry forecasts to conservative policy review."""
import argparse
from pathlib import Path
import pandas as pd

from gpuflux.forecast_runner import generate_forecasts
from gpuflux.telemetry_margin import calibrate_telemetry_margins
from gpuflux.telemetry_policy_bridge import build_telemetry_policy_advisory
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
    manifest = build_split_manifest(aligned, TemporalSplit(
        args.train_end, args.validation_end, args.test_end, args.gap_hours))
    forecasts = generate_forecasts(aligned, first_target_hour=args.first_target_hour)
    partitions = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"})
    forecasts = forecasts.merge(
        partitions, on=["gpu_type", "target_time_s"], how="left", validate="one_to_one")
    forecasts = forecasts[forecasts.partition.isin(["validation", "test"])].drop(
        columns=["partition"])
    calibration, test_detail = calibrate_telemetry_margins(
        forecasts, manifest, coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows)
    advisory, summary = build_telemetry_policy_advisory(
        aligned, test_detail,
        sm_pressure_threshold_pct=args.sm_pressure_threshold,
        memory_guardrail_pct=args.memory_guardrail)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "manifest": (manifest, "gpuflux_m33_temporal_manifest.csv"),
        "forecasts": (forecasts, "gpuflux_m33_forecasts.csv"),
        "calibration": (calibration, "gpuflux_m33_margin_calibration.csv"),
        "advisory": (advisory, "gpuflux_m33_policy_advisory.csv"),
        "summary": (summary, "gpuflux_m33_policy_summary.csv"),
    }
    for label, (frame, filename) in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved {label}: {path}")
    print("\nCALIBRATION")
    print(calibration.to_string(index=False))
    print("\nHELD-OUT POLICY SIGNAL SUMMARY")
    print(summary.to_string(index=False))
    print("\nGUARDRAIL")
    print("No GPU-count changes are inferred. Aggregate telemetry does not identify safe GPU removal.")


if __name__ == "__main__":
    main()
