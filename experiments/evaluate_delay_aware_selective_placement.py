"""Milestone 38: delay-aware selective placement under forecast stress.

The lead-time forecast is generated from a controlled synthetic demand sequence
and represents a forecast issued now for demand at the simulator's expected
placement-activation step. It is not a runtime peek at future observations.
Thresholds are reported as a sensitivity sweep, not selected on held-out data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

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
from gpuflux.selective_risk_aware_placement import (
    simulate_selective_risk_aware_placement,
    summarize_selective_risk_aware_placement,
)

FORECAST_SCENARIOS = {
    "perfect": 1.00,
    "underforecast_25pct": 0.75,
    "overforecast_25pct": 1.25,
}
DELAYS = (0, 1, 2)
REVIEW_THRESHOLDS = (0.5, 1.0, 2.0)


def _true_demand(index: int, burst_length: int) -> dict[str, float]:
    active = "chat" if (index // burst_length) % 2 == 0 else "embed"
    return {
        "chat": 4.0 if active == "chat" else 0.0,
        "embed": 4.0 if active == "embed" else 0.0,
    }


def build_lead_forecasts(*, steps: int, burst_length: int, delay: int,
                         forecast_factor: float) -> list[dict[str, float]]:
    """Synthetic forecasts issued now for demand at t + delay + 1."""
    if steps < 2 or burst_length < 1 or delay < 0 or forecast_factor < 0:
        raise ValueError("Invalid lead-forecast scenario parameters")
    return [
        {
            name: value * forecast_factor
            for name, value in _true_demand(min(i + delay + 1, steps), burst_length).items()
        }
        for i in range(steps)
    ]


def evaluate(*, steps: int = 36, burst_length: int = 6,
             gpu_count: int = 2, gpu_memory_gib: float = 8.0,
             delays: tuple[int, ...] = DELAYS,
             thresholds: tuple[float, ...] = REVIEW_THRESHOLDS):
    if not thresholds or any(value < 0 for value in thresholds):
        raise ValueError("thresholds must be nonempty and nonnegative")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("thresholds must be unique")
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
            baseline_policies = []
            for policy in ("reactive", "predictive"):
                rows = simulate_migration_placement(
                    models, workload, config, policy=policy,
                    load_delay_steps=delay,
                )
                baseline_policies.append((policy, rows, summarize_migration_placement(rows)))

            selective_rows = simulate_selective_risk_aware_placement(
                models, workload, config, review_threshold=0.5,
                load_delay_steps=delay,
            )
            baseline_policies.append((
                "selective_disagreement", selective_rows,
                summarize_selective_risk_aware_placement(selective_rows),
            ))

            for policy, rows, summary in baseline_policies:
                record = dict(summary)
                record.update({
                    "scenario": scenario, "forecast_factor": factor,
                    "load_delay_steps": delay, "policy": policy,
                    "review_threshold": 0.5 if policy == "selective_disagreement" else None,
                    "forecast_horizon_steps": 1,
                    "service_gap_steps": sum(
                        row["total_demand"] > 0 and row["total_served"] == 0
                        for row in rows
                    ),
                    "pending_demand_steps": sum(
                        row["pending_ready_step"] is not None and row["total_demand"] > 0
                        for row in rows
                    ),
                })
                summaries.append(record)
                for row in rows:
                    details.append({
                        "scenario": scenario, "forecast_factor": factor,
                        "load_delay_steps": delay, "policy": policy,
                        "review_threshold": record["review_threshold"],
                        **row,
                    })

            for threshold in thresholds:
                rows = simulate_delay_aware_selective_placement(
                    models, workload, lead, config,
                    review_threshold=threshold, load_delay_steps=delay,
                )
                summary = summarize_delay_aware_selective_placement(rows)
                record = dict(summary)
                record.update({
                    "scenario": scenario, "forecast_factor": factor,
                    "load_delay_steps": delay,
                    "review_threshold": threshold,
                    "service_gap_steps": summary["service_gap_steps"],
                })
                summaries.append(record)
                for row in rows:
                    details.append({
                        "scenario": scenario, "forecast_factor": factor,
                        "load_delay_steps": delay, **row,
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
    detail_path = args.output_dir / "gpuflux_m38_delay_aware_detail.csv"
    summary_path = args.output_dir / "gpuflux_m38_delay_aware_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    print("GPUFLUX MILESTONE 38 — DELAY-AWARE SELECTIVE PLACEMENT")
    print(summary.to_string(index=False))
    print(f"\nSaved detail: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print("\nSynthetic simulator evidence only; no production SLO or savings claim.")


if __name__ == "__main__":
    main()
