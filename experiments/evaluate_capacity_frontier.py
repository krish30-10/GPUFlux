"""Run: python experiments/evaluate_capacity_frontier.py"""
import csv
import json
from pathlib import Path

from gpuflux.capacity_evaluation import (
    evaluate_capacity_frontier, matched_reactive_comparison,
)
from gpuflux.memory_scheduler import DemandStep, SchedulerConfig

demand = [1, 1, 1, 1, 6, 7, 6, 2, 1, 1, 1, 1, 5, 7, 6, 2, 1, 1, 1, 1]
steps = [
    DemandStep(value, demand[i + 1] if i + 1 < len(demand) else value)
    for i, value in enumerate(demand)
]
config = SchedulerConfig(
    gpu_count=8, gpu_memory_gib=40, model_memory_gib=30,
    compute_per_gpu=1.0, provision_delay_steps=1,
    model_load_delay_steps=1, min_active_gpus=1,
)
records = evaluate_capacity_frontier(steps, config)
comparison = matched_reactive_comparison(records)
output = Path("/kaggle/working/gpuflux_capacity_frontier.csv")
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
print("GPUFLUX MILESTONE 25 — CAPACITY FRONTIER")
for row in records:
    print(
        f"{row['policy']:25s} floor={row['min_active_gpus']} "
        f"GPU-steps={row['gpu_steps']:3d} "
        f"served={row['served_fraction']:.4f}"
    )
print("\nBEST REACTIVE WITHIN MEMORY-AWARE CAPACITY BUDGET")
print(json.dumps(comparison, indent=2))
print("\nSaved:", output)
print("CAUTION: This is a floor sweep, not a fully optimized reactive policy.")
