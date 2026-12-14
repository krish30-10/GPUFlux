"""Final frozen GPUFlux policy validation on Alibaba MaaS 2026 hourly telemetry."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.final_2026_validation import evaluate_final_2026_trace
from gpuflux.temporal_validation import TemporalSplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, required=True,
                        help="Prepared hourly 2026 Alibaba MaaS aligned telemetry CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--train-end", type=int, default=96)
    parser.add_argument("--validation-end", type=int, default=120)
    parser.add_argument("--test-end", type=int, default=168)
    parser.add_argument("--gap-hours", type=int, default=1)
    parser.add_argument("--first-target-hour", type=int, default=48)
    parser.add_argument("--target-sm-fraction", type=float, default=0.65)
    parser.add_argument("--scale-up-delay-steps", type=int, default=1)
    parser.add_argument("--scale-down-delay-steps", type=int, default=1)
    parser.add_argument("--cooldown-steps", type=int, default=1)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--minimum-calibration-rows", type=int, default=8)
    args = parser.parse_args()

    aligned = pd.read_csv(args.aligned)
    detail, summary, forecast_summary, calibration, manifest = evaluate_final_2026_trace(
        aligned,
        split=TemporalSplit(
            args.train_end, args.validation_end, args.test_end, args.gap_hours
        ),
        first_target_hour=args.first_target_hour,
        target_sm_fraction=args.target_sm_fraction,
        scale_up_delay_steps=args.scale_up_delay_steps,
        scale_down_delay_steps=args.scale_down_delay_steps,
        cooldown_steps=args.cooldown_steps,
        coverage=args.coverage,
        minimum_calibration_rows=args.minimum_calibration_rows,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "detail": (detail, "gpuflux_final_2026_policy_detail.csv"),
        "summary": (summary, "gpuflux_final_2026_policy_summary.csv"),
        "forecast_summary": (forecast_summary, "gpuflux_final_2026_forecast_summary.csv"),
        "calibration": (calibration, "gpuflux_final_2026_margin_calibration.csv"),
        "manifest": (manifest, "gpuflux_final_2026_temporal_manifest.csv"),
    }
    for name, (frame, filename) in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=False)
        print(f"Saved {name}: {path}")

    print("\nGPUFLUX — FINAL 2026 ALIBABA TRACE VALIDATION")
    print(summary.to_string(index=False))
    print("\nFORECAST MODEL TEST SUMMARY")
    print(forecast_summary.to_string(index=False))
    print("\nEvidence boundary:")
    print("- Static, reactive and predictive policies share each GPU's held-out test window.")
    print("- Forecast model selection and safety-margin calibration use validation only.")
    print("- Reference GPU count is derived from train+validation allocation only.")
    print("- Capacity-time reductions are counterfactual proxies, not physical GPU savings.")
    print("- Alibaba aggregate telemetry does not measure request latency, throughput, queues or SLOs.")


if __name__ == "__main__":
    main()
