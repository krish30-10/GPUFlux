"""Milestone 35.1: selective risk-gating sensitivity under forecast disagreement.

The review score is an ex-ante L1 disagreement proxy between current demand and
the issued next-step forecast. It is not realized forecast error or a calibrated
production classifier. All workloads and policy decisions are synthetic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpuflux.migration_placement import simulate_migration_placement, summarize_migration_placement
from gpuflux.migration_robustness import build_switching_workload
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig
from gpuflux.selective_risk_aware_placement import (
    build_selective_review_flags,
    simulate_selective_risk_aware_placement,
    summarize_selective_risk_aware_placement,
)


def evaluate(
    *, steps: int = 36, burst_length: int = 6,
    delays: tuple[int, ...] = (0, 1, 2),
    forecast_scenarios: dict[str, float] | None = None,
    review_thresholds: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0),
    gpu_count: int = 2, gpu_memory_gib: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenarios = forecast_scenarios or {
        "perfect": 1.0, "underforecast_25pct": 0.75,
        "overforecast_25pct": 1.25,
    }
    if not review_thresholds or any(value < 0 for value in review_thresholds):
        raise ValueError("review_thresholds must be nonempty and nonnegative")
    if len(set(review_thresholds)) != len(review_thresholds):
        raise ValueError("review_thresholds must be unique")
    models = [ModelSpec("chat", 20.0, 4.0), ModelSpec("embed", 10.0, 4.0)]
    config = PlacementConfig(gpu_count, gpu_memory_gib)
    details, summaries = [], []

    for scenario, factor in scenarios.items():
        workload = build_switching_workload(
            steps=steps, burst_length=burst_length, forecast_factor=factor
        )
        base_flags, scores = build_selective_review_flags(
            workload, [model.name for model in models], review_threshold=0.5
        )
        for delay in delays:
            for policy in ("reactive", "predictive"):
                rows = simulate_migration_placement(
                    models, workload, config, policy=policy, load_delay_steps=delay
                )
                summary = summarize_migration_placement(rows)
                summary.update({
                    "scenario": scenario, "forecast_factor": factor,
                    "load_delay_steps": delay, "policy": policy,
                    "risk_review_steps": None, "reactive_fallback_steps": None,
                    "forecast_enabled_fraction": None,
                    "service_gap_steps": sum(
                        r["total_demand"] > 0 and r["total_served"] == 0 for r in rows
                    ),
                })
                summaries.append(summary)
                for row in rows:
                    details.append({
                        "scenario": scenario, "forecast_factor": factor,
                        "load_delay_steps": delay, "review_threshold": None,
                        "forecast_disagreement_score": scores[row["step"]],
                        "risk_review_active": None, **row,
                    })

            for threshold in review_thresholds:
                rows = simulate_selective_risk_aware_placement(
                    models, workload, config, review_threshold=threshold,
                    load_delay_steps=delay,
                )
                summary = summarize_selective_risk_aware_placement(rows)
                summary.update({
                    "scenario": scenario, "forecast_factor": factor,
                    "load_delay_steps": delay,
                    "service_gap_steps": sum(
                        r["total_demand"] > 0 and r["total_served"] == 0 for r in rows
                    ),
                })
                summaries.append(summary)
                for row in rows:
                    details.append({
                        "scenario": scenario, "forecast_factor": factor,
                        "load_delay_steps": delay, **row,
                    })

            # Preserve the original Milestone 35 fixed-threshold result as a
            # comparator, clearly labeled rather than silently redefining it.
            fixed_flags = [
                sum((step.forecast_next or {}).values()) >= 4.0 for step in workload
            ]
            fixed_rows = simulate_migration_placement(
                models,
                [
                    type(step)(dict(step.demand),
                               dict(step.forecast_next or {}) if flag else dict(step.demand))
                    for step, flag in zip(workload, fixed_flags)
                ],
                config, policy="predictive", load_delay_steps=delay,
            )
            fixed_summary = summarize_migration_placement(fixed_rows)
            fixed_summary.update({
                "policy": "m35_fixed_threshold_comparator",
                "scenario": scenario, "forecast_factor": factor,
                "load_delay_steps": delay,
                "risk_review_steps": sum(fixed_flags),
                "reactive_fallback_steps": len(fixed_flags) - sum(fixed_flags),
                "forecast_enabled_fraction": sum(fixed_flags) / len(fixed_flags),
                "review_threshold": 4.0,
                "service_gap_steps": sum(
                    r["total_demand"] > 0 and r["total_served"] == 0 for r in fixed_rows
                ),
            })
            summaries.append(fixed_summary)

    return pd.DataFrame(details), pd.DataFrame(summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--burst-length", type=int, default=6)
    parser.add_argument("--gpu-count", type=int, default=2)
    parser.add_argument("--gpu-memory-gib", type=float, default=30.0)
    args = parser.parse_args()
    detail, summary = evaluate(
        steps=args.steps, burst_length=args.burst_length,
        gpu_count=args.gpu_count, gpu_memory_gib=args.gpu_memory_gib,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "gpuflux_m35_1_selective_risk_detail.csv"
    summary_path = args.output_dir / "gpuflux_m35_1_selective_risk_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved detail: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print("\nMILESTONE 35.1 — SELECTIVE RISK-GATING SENSITIVITY")
    print(summary.to_string(index=False))
    print("\nGate definition: normalized L1 disagreement between current synthetic")
    print("demand and issued next-step forecast; not realized forecast error.")


if __name__ == "__main__":
    main()
