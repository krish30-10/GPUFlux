"""Milestone 37: service-first calibration and robust fallback evaluation.

Workloads and uncertainty widths are synthetic. Calibration selects policy
parameters; held-out stress scenarios are evaluated only after selection.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.calibration_selection import select_calibration_candidate
from gpuflux.migration_placement import (
    simulate_migration_placement,
    summarize_migration_placement,
)
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.selective_risk_aware_placement import (
    simulate_selective_risk_aware_placement,
    summarize_selective_risk_aware_placement,
)
from gpuflux.uncertainty_aware_placement import (
    simulate_uncertainty_aware_placement,
    summarize_uncertainty_aware_placement,
)


CALIBRATION_SCENARIOS = {
    "calibration_nominal": (1.00, 0.10),
    "calibration_under_10pct": (0.90, 0.15),
    "calibration_over_10pct": (1.10, 0.15),
}
HELD_OUT_SCENARIOS = {
    "heldout_under_25pct": (0.75, 0.25),
    "heldout_over_25pct": (1.25, 0.25),
    "heldout_underforecast_understated_uncertainty": (0.75, 0.05),
    "heldout_overforecast_understated_uncertainty": (1.25, 0.05),
}
THRESHOLDS = (0.10, 0.20, 0.35, 0.60, 1.00)
MULTIPLIERS = (0.0, 1.0, 2.0)
MIN_CALIBRATION_SERVED_FRACTION = 0.95


def build_scenario(*, steps: int, burst_length: int, forecast_factor: float,
                   uncertainty_fraction: float):
    if steps < 2 or burst_length < 1:
        raise ValueError("steps must be >= 2 and burst_length must be positive")
    if forecast_factor < 0 or uncertainty_fraction < 0:
        raise ValueError("forecast factor and uncertainty fraction must be nonnegative")
    demand = []
    for index in range(steps + 1):
        active = "chat" if (index // burst_length) % 2 == 0 else "embed"
        demand.append({
            "chat": 5.0 if active == "chat" else 0.0,
            "embed": 5.0 if active == "embed" else 0.0,
        })
    workload, uncertainty = [], []
    for index in range(steps):
        issued = {name: value * forecast_factor
                  for name, value in demand[index + 1].items()}
        workload.append(MultiModelStep(dict(demand[index]), issued))
        uncertainty.append({
            name: max(abs(issued[name]), demand[index][name]) * uncertainty_fraction
            for name in ("chat", "embed")
        })
    return workload, uncertainty


def _run_uncertainty(models, config, workload, uncertainty, threshold,
                     multiplier, delay):
    rows = simulate_uncertainty_aware_placement(
        models, workload, uncertainty, config,
        uncertainty_threshold=threshold,
        uncertainty_multiplier=multiplier,
        load_delay_steps=delay,
    )
    return summarize_uncertainty_aware_placement(rows)


def calibrate(models, config, *, steps=36, burst_length=6, delays=(0, 1)):
    candidates = []
    for threshold in THRESHOLDS:
        for multiplier in MULTIPLIERS:
            summaries = []
            for scenario, (factor, uncertainty_fraction) in CALIBRATION_SCENARIOS.items():
                workload, uncertainty = build_scenario(
                    steps=steps, burst_length=burst_length,
                    forecast_factor=factor,
                    uncertainty_fraction=uncertainty_fraction,
                )
                for delay in delays:
                    summary = _run_uncertainty(
                        models, config, workload, uncertainty,
                        threshold, multiplier, delay,
                    )
                    summary.update({
                        "split": "calibration", "scenario": scenario,
                        "forecast_factor": factor,
                        "uncertainty_fraction": uncertainty_fraction,
                        "load_delay_steps": delay,
                    })
                    summaries.append(summary)
            worst_served = min(row["served_fraction"] for row in summaries)
            mean_replica_steps = sum(
                row["resident_replica_steps"] for row in summaries
            ) / len(summaries)
            candidates.append({
                "uncertainty_threshold": threshold,
                "uncertainty_multiplier": multiplier,
                "worst_calibration_served_fraction": worst_served,
                "mean_calibration_resident_replica_steps": mean_replica_steps,
            })
    selected = select_calibration_candidate(
        candidates,
        minimum_served_fraction=MIN_CALIBRATION_SERVED_FRACTION,
    )
    grid = pd.DataFrame(candidates)
    grid["feasible"] = (
        grid["worst_calibration_served_fraction"]
        >= MIN_CALIBRATION_SERVED_FRACTION
    )
    grid["selection_mode"] = selected["selection_mode"]
    return selected, grid


def evaluate(*, steps=36, burst_length=6, gpu_count=2, gpu_memory_gib=8.0,
             delays=(0, 1)):
    models = [ModelSpec("chat", 8.0, 4.0), ModelSpec("embed", 8.0, 4.0)]
    config = PlacementConfig(gpu_count, gpu_memory_gib)
    selected, calibration_grid = calibrate(
        models, config, steps=steps, burst_length=burst_length, delays=delays
    )
    test_rows = []
    for scenario, (factor, uncertainty_fraction) in HELD_OUT_SCENARIOS.items():
        workload, uncertainty = build_scenario(
            steps=steps, burst_length=burst_length,
            forecast_factor=factor, uncertainty_fraction=uncertainty_fraction,
        )
        for delay in delays:
            for policy in ("reactive", "predictive"):
                rows = simulate_migration_placement(
                    models, workload, config, policy=policy,
                    load_delay_steps=delay,
                )
                summary = summarize_migration_placement(rows)
                summary.update({
                    "split": "held_out_test", "scenario": scenario,
                    "forecast_factor": factor,
                    "uncertainty_fraction": uncertainty_fraction,
                    "load_delay_steps": delay, "policy": policy,
                    "service_gap_steps": sum(
                        r["total_demand"] > 0 and r["total_served"] == 0 for r in rows
                    ),
                })
                test_rows.append(summary)

            selective_rows = simulate_selective_risk_aware_placement(
                models, workload, config, review_threshold=0.5,
                load_delay_steps=delay,
            )
            selective = summarize_selective_risk_aware_placement(selective_rows)
            selective.update({
                "split": "held_out_test", "scenario": scenario,
                "forecast_factor": factor,
                "uncertainty_fraction": uncertainty_fraction,
                "load_delay_steps": delay, "policy": "selective_disagreement",
                "service_gap_steps": sum(
                    r["total_demand"] > 0 and r["total_served"] == 0
                    for r in selective_rows
                ),
            })
            test_rows.append(selective)

            uncertainty_summary = _run_uncertainty(
                models, config, workload, uncertainty,
                selected["uncertainty_threshold"],
                selected["uncertainty_multiplier"], delay,
            )
            uncertainty_summary.update({
                "split": "held_out_test", "scenario": scenario,
                "forecast_factor": factor,
                "uncertainty_fraction": uncertainty_fraction,
                "load_delay_steps": delay,
                "policy": "uncertainty_aware_selected",
                "service_gap_steps": sum(
                    r["total_demand"] > 0 and r["total_served"] == 0
                    for r in simulate_uncertainty_aware_placement(
                        models, workload, uncertainty, config,
                        uncertainty_threshold=selected["uncertainty_threshold"],
                        uncertainty_multiplier=selected["uncertainty_multiplier"],
                        load_delay_steps=delay,
                    )
                ),
                "fallback_strategy": "demand_envelope",
                "selection_mode": selected["selection_mode"],
            })
            test_rows.append(uncertainty_summary)
    return selected, calibration_grid, pd.DataFrame(test_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--burst-length", type=int, default=6)
    parser.add_argument("--gpu-count", type=int, default=2)
    parser.add_argument("--gpu-memory-gib", type=float, default=8.0)
    args = parser.parse_args()
    selected, grid, test = evaluate(
        steps=args.steps, burst_length=args.burst_length,
        gpu_count=args.gpu_count, gpu_memory_gib=args.gpu_memory_gib,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = args.output_dir / "gpuflux_m37_calibration_grid.csv"
    test_path = args.output_dir / "gpuflux_m37_heldout_comparison.csv"
    selection_path = args.output_dir / "gpuflux_m37_selected_policy.json"
    grid.to_csv(grid_path, index=False)
    test.to_csv(test_path, index=False)
    pd.Series(selected).to_json(selection_path, indent=2)
    print("GPUFLUX MILESTONE 37 — SERVICE-FIRST CALIBRATION + ROBUST FALLBACK")
    print("CALIBRATION SELECTION")
    print(pd.Series(selected).to_string())
    print("\nHELD-OUT COMPARISON")
    print(test.to_string(index=False))
    print(f"\nSaved: {grid_path}")
    print(f"Saved: {test_path}")
    print(f"Saved: {selection_path}")
    print("\nAll results are synthetic simulator evidence, not production SLO claims.")


if __name__ == "__main__":
    main()
