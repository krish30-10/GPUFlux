"""Run Milestone 31 calibration-selected safety-margin evaluation."""
from __future__ import annotations

import pandas as pd

from gpuflux.adaptive_margin import evaluate_validation_selected_margin
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig


def main():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    selection, calibration, test = evaluate_validation_selected_margin(
        models,
        PlacementConfig(gpu_count=2, gpu_memory_gib=8),
        # Selection sees these cases only.
        calibration_scenarios={
            "calibration_under_25pct": 0.75,
            "calibration_unbiased": 1.00,
        },
        # These distinct, unseen scenarios are held out until selection freezes.
        test_scenarios={
            "test_under_30pct": 0.70,
            "test_under_20pct": 0.80,
            "test_over_20pct": 1.20,
        },
        candidate_margins=(0.0, 0.10, 0.25, 0.50),
        fixed_margins=(0.0, 0.10, 0.25, 0.50),
        minimum_served_fraction=0.95,
        delays=(0, 1, 2),
        steps=36,
        burst_length=6,
        demand_level=5.0,
    )
    calibration_frame = pd.DataFrame(calibration)
    test_frame = pd.DataFrame(test)
    calibration_frame.to_csv("gpuflux_adaptive_margin_calibration.csv", index=False)
    test_frame.to_csv("gpuflux_adaptive_margin_test.csv", index=False)
    pd.DataFrame([selection]).to_csv(
        "gpuflux_adaptive_margin_selection.csv", index=False
    )
    summary = (
        test_frame.groupby(["policy_label", "safety_margin"], as_index=False)
        .agg(
            test_scenarios=("forecast_scenario", "nunique"),
            evaluated_cases=("served_fraction", "size"),
            mean_served_fraction=("served_fraction", "mean"),
            worst_served_fraction=("served_fraction", "min"),
            total_shortfall=("total_shortfall", "sum"),
            allocated_compute_steps=("allocated_compute_steps", "sum"),
            unused_compute_steps=("unused_compute_steps", "sum"),
            service_gap_steps=("service_gap_steps", "sum"),
            partial_service_steps=("partial_service_steps", "sum"),
        )
        .sort_values(["worst_served_fraction", "unused_compute_steps"],
                     ascending=[False, True])
    )
    summary.to_csv("gpuflux_adaptive_margin_test_summary.csv", index=False)
    print("SELECTION")
    print(selection)
    print("\nHELD-OUT TEST COMPARISON")
    print(summary.to_string(index=False))
    print("\nSaved calibration, test detail, selection and summary CSV files.")


if __name__ == "__main__":
    main()
