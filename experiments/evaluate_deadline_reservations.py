"""Milestone 39: deadline-aware capacity reservation sensitivity experiment.

All forecasts are synthetic issuance-time inputs generated from the controlled
switching workload. They isolate reservation timing and are not real telemetry
forecasts or deployable future observations.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.deadline_reservation import (
    simulate_deadline_reservations,
    summarize_deadline_reservations,
)
from gpuflux.delay_aware_selective_placement import (
    simulate_delay_aware_selective_placement,
    summarize_delay_aware_selective_placement,
)
from gpuflux.migration_placement import (
    simulate_migration_placement,
    summarize_migration_placement,
)
from gpuflux.migration_robustness import build_switching_workload
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
FORECAST_SCENARIOS = {
    "perfect": 1.00,
    "underforecast_25pct": 0.75,
    "overforecast_25pct": 1.25,
}
DELAYS = (0, 1, 2)
THRESHOLD = 0.5


def _true_demand(index: int, burst_length: int) -> dict[str, float]:
    active = "chat" if (index // burst_length) % 2 == 0 else "embed"
    return {
        "chat": 4.0 if active == "chat" else 0.0,
        "embed": 4.0 if active == "embed" else 0.0,
    }


def build_lead_forecasts(*, steps: int, burst_length: int, delay: int,
                         forecast_factor: float):
    if steps < 2 or burst_length < 1 or delay < 0 or forecast_factor < 0:
        raise ValueError("Invalid lead-forecast scenario parameters")
    return [
        {name: value * forecast_factor
         for name, value in _true_demand(min(i + delay + 1, steps), burst_length).items()}
        for i in range(steps)
    ]


def evaluate(*, steps: int = 36, burst_length: int = 6,
             gpu_count: int = 2, gpu_memory_gib: float = 8.0,
             delays: tuple[int, ...] = DELAYS):
    models = [ModelSpec("chat", 8.0, 4.0), ModelSpec("embed", 8.0, 4.0)]
    config = PlacementConfig(gpu_count, gpu_memory_gib)
    summaries, details = [], []
    for scenario, factor in FORECAST_SCENARIOS.items():
        workload = build_switching_workload(
            steps=steps, burst_length=burst_length, forecast_factor=factor
        )
        for delay in delays:
            lead = build_lead_forecasts(
                steps=steps, burst_length=burst_length, delay=delay,
                forecast_factor=factor,
            )
            # All forecast-driven policies must receive the same issuance-time
            # forecast for the demand expected at their actual activation step.
            lead_workload = [
                MultiModelStep(demand=dict(step.demand), forecast_next=dict(forecast))
                for step, forecast in zip(workload, lead)
            ]
            policies = []
            reactive_rows = simulate_migration_placement(
                models, workload, config, policy="reactive",
                load_delay_steps=delay,
            )
            policies.append((
                "reactive", reactive_rows,
                summarize_migration_placement(reactive_rows),
            ))
            predictive_rows = simulate_migration_placement(
                models, lead_workload, config, policy="predictive",
                load_delay_steps=delay,
            )
            policies.append((
                "predictive_lead_aligned", predictive_rows,
                summarize_migration_placement(predictive_rows),
            ))
            selective = simulate_delay_aware_selective_placement(
                models, workload, lead, config,
                review_threshold=THRESHOLD, load_delay_steps=delay,
            )
            policies.append((
                "delay_aware_selective", selective,
                summarize_delay_aware_selective_placement(selective),
            ))
            reserved = simulate_deadline_reservations(
                models, workload, lead, config, load_delay_steps=delay,
            )
            policies.append((
                "deadline_aware_reservation", reserved,
                summarize_deadline_reservations(reserved),
            ))
            for policy, rows, summary in policies:
                record = dict(summary)
                record.update({
                    "scenario": scenario,
                    "forecast_factor": factor,
                    "load_delay_steps": delay,
                    "policy": policy,
                })
                summaries.append(record)
                for row in rows:
                    details.append({
                        "scenario": scenario,
                        "forecast_factor": factor,
                        "load_delay_steps": delay,
                        **row,
                    })
    return pd.DataFrame(details), pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--burst-length", type=int, default=6)
    parser.add_argument("--gpu-count", type=int, default=2)
    parser.add_argument("--gpu-memory-gib", type=float, default=8.0)
    args = parser.parse_args()
    detail, summary = evaluate(
        steps=args.steps, burst_length=args.burst_length,
        gpu_count=args.gpu_count, gpu_memory_gib=args.gpu_memory_gib,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "gpuflux_m39_reservation_detail.csv"
    summary_path = args.output_dir / "gpuflux_m39_reservation_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    print("GPUFLUX MILESTONE 39 — DEADLINE-AWARE CAPACITY RESERVATION")
    print(summary.to_string(index=False))
    print(f"\nSaved detail: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print("\nSynthetic simulator evidence only; no production SLO or savings claim.")


if __name__ == "__main__":
    main()
