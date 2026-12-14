"""Run Milestone 30 forecast threshold and safety-margin sensitivity."""
from __future__ import annotations

import pandas as pd

from gpuflux.forecast_margin import evaluate_forecast_margin_sensitivity
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig


def main():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    rows = evaluate_forecast_margin_sensitivity(
        models, PlacementConfig(gpu_count=2, gpu_memory_gib=8),
        margins=(0.0, 0.10, 0.25, 0.50),
        delays=(0, 1, 2), steps=36, burst_length=6, demand_level=5.0,
    )
    frame = pd.DataFrame(rows).sort_values(
        ["forecast_scenario", "load_delay_steps", "safety_margin"]
    )
    output = "gpuflux_forecast_margin_sensitivity.csv"
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
