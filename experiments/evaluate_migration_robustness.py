"""Run the Milestone 29 forecast/migration robustness grid."""
from __future__ import annotations

import pandas as pd

from gpuflux.migration_robustness import evaluate_migration_robustness
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig


def main():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    rows = evaluate_migration_robustness(
        models, PlacementConfig(gpu_count=1, gpu_memory_gib=8),
        delays=(0, 1, 2), steps=36, burst_length=6,
    )
    frame = pd.DataFrame(rows).sort_values(
        ["forecast_scenario", "load_delay_steps", "policy"]
    )
    output = "gpuflux_migration_robustness.csv"
    frame.to_csv(output, index=False)
    print(frame.to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
