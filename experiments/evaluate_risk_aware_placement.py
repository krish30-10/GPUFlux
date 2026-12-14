"""Milestone 35: evaluate review-gated predictive placement on synthetic workloads.

The review trigger is deliberately synthetic and is not fitted to Alibaba
aggregate GPU telemetry. It exercises the decision interface until a validated
request-level/placement-level signal can be connected without semantic leakage.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.migration_placement import (
    simulate_migration_placement,
    summarize_migration_placement,
)
from gpuflux.migration_robustness import build_switching_workload
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig
from gpuflux.risk_aware_placement import (
    simulate_risk_aware_placement,
    summarize_risk_aware_placement,
)


def evaluate(
    *, steps: int = 36, burst_length: int = 6,
    delays: tuple[int, ...] = (0, 1, 2),
    forecast_scenarios: dict[str, float] | None = None,
    gpu_count: int = 2, gpu_memory_gib: float = 30.0,
    review_threshold: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenarios = forecast_scenarios or {
        "perfect": 1.0, "underforecast_25pct": 0.75,
        "overforecast_25pct": 1.25,
    }
    models = [ModelSpec("chat", 20.0, 4.0), ModelSpec("embed", 10.0, 4.0)]
    config = PlacementConfig(gpu_count, gpu_memory_gib)
    detail = []
    summaries = []

    for scenario, factor in scenarios.items():
        workload = build_switching_workload(
            steps=steps, burst_length=burst_length, forecast_factor=factor
        )
        # Synthetic pressure-review trigger: flag only when the issued
        # next-step demand forecast crosses a declared aggregate threshold.
        # It is not presented as a calibrated production pressure classifier.
        flags = [
            sum((step.forecast_next or {}).values()) >= review_threshold
            for step in workload
        ]
        for delay in delays:
            for policy in ("reactive", "predictive"):
                rows = simulate_migration_placement(
                    models, workload, config, policy=policy,
                    load_delay_steps=delay,
                )
                summary = summarize_migration_placement(rows)
                summary.update({
                    "scenario": scenario, "forecast_factor": factor,
                    "load_delay_steps": delay, "policy": policy,
                    "risk_review_steps": sum(flags),
                    "reactive_fallback_steps": 0,
                    "service_gap_steps": sum(
                        r["total_demand"] > 0 and r["total_served"] == 0 for r in rows
                    ),
                })
                summaries.append(summary)
                for row in rows:
                    detail.append({
                        "scenario": scenario, "forecast_factor": factor,
                        "load_delay_steps": delay, **row,
                    })

            gated = simulate_risk_aware_placement(
                models, workload, config, risk_review_flags=flags,
                load_delay_steps=delay,
            )
            summary = summarize_risk_aware_placement(gated)
            summary.update({
                "scenario": scenario, "forecast_factor": factor,
                "load_delay_steps": delay,
                "service_gap_steps": sum(
                    r["total_demand"] > 0 and r["total_served"] == 0 for r in gated
                ),
                "review_threshold": review_threshold,
            })
            summaries.append(summary)
            for row in gated:
                detail.append({
                    "scenario": scenario, "forecast_factor": factor,
                    "load_delay_steps": delay, **row,
                })

    return pd.DataFrame(detail), pd.DataFrame(summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--burst-length", type=int, default=6)
    parser.add_argument("--gpu-count", type=int, default=2)
    parser.add_argument("--gpu-memory-gib", type=float, default=30.0)
    parser.add_argument("--review-threshold", type=float, default=4.0)
    args = parser.parse_args()

    detail, summary = evaluate(
        steps=args.steps, burst_length=args.burst_length,
        gpu_count=args.gpu_count, gpu_memory_gib=args.gpu_memory_gib,
        review_threshold=args.review_threshold,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "gpuflux_m35_risk_aware_placement_detail.csv"
    summary_path = args.output_dir / "gpuflux_m35_risk_aware_placement_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved detail: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print("\nMILESTONE 35 — RISK-AWARE PLACEMENT")
    print(summary.to_string(index=False))
    print("\nInterpretation: synthetic review-gated placement only; no production")
    print("throughput, latency, SLO, memory-safe scale-down, or cost claim.")


if __name__ == "__main__":
    main()
