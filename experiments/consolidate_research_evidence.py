"""Consolidate GPUFlux Kaggle research outputs without retraining forecasts.

Usage:
    python experiments/consolidate_research_evidence.py --input-dir /kaggle/working
    python experiments/consolidate_research_evidence.py --input-dir /kaggle/working --output-dir /kaggle/working

Requires pandas. Fails on missing inputs, duplicate GPU labels, or mismatched coverage.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

INPUTS = {
    "forecast": "gpuflux_compute_pressure_forecast_metrics.csv",
    "uncertainty": "gpuflux_paired_forecast_uncertainty.csv",
    "robustness": "gpuflux_bootstrap_block_robustness.csv",
    "adaptive": "gpuflux_adaptive_forecast_summary.csv",
    "policy": "gpuflux_observed_scale_policy_results.csv",
    "memory": "gpuflux_memory_feasibility_diagnostics.csv",
}


def consolidate(input_dir: Path) -> pd.DataFrame:
    frames = {}
    for name, filename in INPUTS.items():
        path = input_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment output missing: {path}")
        frames[name] = pd.read_csv(path)

    forecast = frames["forecast"]
    if forecast.duplicated(["gpu_label", "forecast_model"]).any():
        raise ValueError("Duplicate GPU/model forecast metrics")
    pivot = forecast.pivot(
        index="gpu_label", columns="forecast_model",
        values="mae_sm_percentage_points",
    ).rename(columns={
        "univariate": "univariate_mae",
        "application_aware": "application_aware_mae",
        "seasonal": "seasonal_mae",
    }).reset_index()
    for col in ("univariate_mae", "application_aware_mae", "seasonal_mae"):
        if col not in pivot:
            raise ValueError(f"Missing forecast model: {col}")

    uncertainty = frames["uncertainty"]
    robustness = frames["robustness"]
    adaptive = frames["adaptive"]
    policy = frames["policy"]
    memory = frames["memory"]
    for name, frame in (("uncertainty", uncertainty), ("adaptive", adaptive),
                        ("memory", memory)):
        if frame["gpu_label"].duplicated().any():
            raise ValueError(f"Duplicate GPU label in {name}")
    if robustness.duplicated(["gpu_label", "block_length_hours"]).any():
        raise ValueError("Duplicate GPU/block-length combination")
    if policy.duplicated(["gpu_label", "policy"]).any():
        raise ValueError("Duplicate GPU/policy combination")

    robust_summary = robustness.groupby("gpu_label", as_index=False).agg(
        bootstrap_intervals_excluding_zero=("ci_excludes_zero", "sum"),
        bootstrap_block_lengths_tested=("block_length_hours", "count"),
    )
    policy_pivot = policy.pivot(
        index="gpu_label", columns="policy", values="allocated_gpu_hours_proxy"
    ).rename(columns={
        "static": "static_gpu_hours_proxy",
        "reactive": "reactive_gpu_hours_proxy",
        "predictive": "predictive_gpu_hours_proxy",
    }).reset_index()
    for col in ("static_gpu_hours_proxy", "reactive_gpu_hours_proxy",
                "predictive_gpu_hours_proxy"):
        if col not in policy_pivot:
            raise ValueError(f"Missing policy: {col}")

    evidence = pivot
    sources = [
        uncertainty[["gpu_label", "observed_mae_improvement_pct",
                     "bootstrap_ci_low_pct", "bootstrap_ci_high_pct"]],
        robust_summary,
        adaptive[["gpu_label", "evaluated_hours", "adaptive_mae",
                  "adaptive_vs_univariate_pct"]],
        policy_pivot,
        memory[["gpu_label", "median_allocated_gpus", "mean_memory_util_pct",
                "memory_above_95pct_fraction"]],
    ]
    for source in sources:
        evidence = evidence.merge(
            source, on="gpu_label", how="inner", validate="one_to_one"
        )
    expected = set(pivot["gpu_label"])
    if not expected or set(evidence["gpu_label"]) != expected:
        raise ValueError("GPU label coverage differs across experiment outputs")

    evidence["predictive_equals_reactive"] = (
        evidence["predictive_gpu_hours_proxy"]
        == evidence["reactive_gpu_hours_proxy"]
    )
    # This is an epistemic limitation, not a measurement of safe capacity.
    evidence["memory_safe_gpu_removal_identifiable"] = False
    evidence["forecast_evaluation_hours"] = 120
    if (forecast["observations"] != 120).any():
        raise ValueError("Expected 120 forecast test hours per GPU/model")
    if (evidence["evaluated_hours"] != 96).any():
        raise ValueError("Expected 96 adaptive post-warmup hours per GPU")
    return evidence.sort_values("gpu_label").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    result = consolidate(args.input_dir)
    output = output_dir / "gpuflux_consolidated_research_evidence.csv"
    result.to_csv(output, index=False)
    print(result.round(4).to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
