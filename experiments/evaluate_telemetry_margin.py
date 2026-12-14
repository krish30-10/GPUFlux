"""Milestone 32: calibrate margins on chronological telemetry validation residuals."""
import argparse
from pathlib import Path
import pandas as pd
from gpuflux.forecast_runner import generate_forecasts
from gpuflux.telemetry_margin import calibrate_telemetry_margins, summarize_telemetry_margin_test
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
    args = parser.parse_args()
    aligned = pd.read_csv(args.aligned)
    manifest = build_split_manifest(aligned, TemporalSplit(
        args.train_end, args.validation_end, args.test_end, args.gap_hours))
    forecasts = generate_forecasts(aligned, first_target_hour=args.first_target_hour)
    # The expanding-history runner emits every target hour, including embargo
    # timestamps. Keep only the predeclared calibration and held-out partitions;
    # the provenance validator deliberately rejects embargo targets.
    target_partitions = manifest[["gpu_type", "time_s", "partition"]].rename(
        columns={"time_s": "target_time_s"})
    forecasts = forecasts.merge(
        target_partitions, on=["gpu_type", "target_time_s"],
        how="left", validate="one_to_one")
    forecasts = forecasts[forecasts["partition"].isin(["validation", "test"])].drop(
        columns=["partition"])
    calibration, detail = calibrate_telemetry_margins(
        forecasts, manifest, coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows)
    summary = summarize_telemetry_margin_test(detail)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "manifest": (manifest, "gpuflux_m32_temporal_manifest.csv"),
        "forecasts": (forecasts, "gpuflux_m32_forecasts.csv"),
        "calibration": (calibration, "gpuflux_m32_margin_calibration.csv"),
        "test_detail": (detail, "gpuflux_m32_test_detail.csv"),
        "summary": (summary, "gpuflux_m32_test_summary.csv"),
    }
    for name, (data, filename) in outputs.items():
        path = args.output_dir / filename
        data.to_csv(path, index=False)
        print(f"Saved {name}: {path}")
    print("\nVALIDATION CALIBRATION")
    print(calibration.to_string(index=False))
    print("\nHELD-OUT TEST")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
