"""Run the Milestone 26 synthetic multi-model placement experiment."""
from pathlib import Path
import pandas as pd

from gpuflux.multi_model_placement import (
    ModelSpec, MultiModelStep, PlacementConfig,
    simulate_multi_model, summarize_multi_model,
)

MODELS = [
    ModelSpec("chat", 20.0, 4.0),
    ModelSpec("embedding", 10.0, 6.0),
    ModelSpec("reranker", 15.0, 3.0),
]
# Deterministic workload with alternating and overlapping application bursts.
DEMANDS = [
    {"chat": 2, "embedding": 2, "reranker": 0},
    {"chat": 4, "embedding": 2, "reranker": 0},
    {"chat": 8, "embedding": 2, "reranker": 0},
    {"chat": 8, "embedding": 8, "reranker": 3},
    {"chat": 4, "embedding": 8, "reranker": 6},
    {"chat": 2, "embedding": 4, "reranker": 6},
    {"chat": 2, "embedding": 2, "reranker": 3},
    {"chat": 6, "embedding": 6, "reranker": 3},
] * 3
STEPS = [
    MultiModelStep(d, DEMANDS[(i + 1) % len(DEMANDS)])
    for i, d in enumerate(DEMANDS)
]
CONFIG = PlacementConfig(gpu_count=4, gpu_memory_gib=30.0)

records = []
details = []
for policy in ("reactive", "predictive", "static"):
    rows = simulate_multi_model(MODELS, STEPS, CONFIG, policy=policy)
    records.append({"policy": policy, **summarize_multi_model(rows)})
    details.extend(rows)

out = Path("/kaggle/working")
summary_path = out / "gpuflux_multi_model_placement_summary.csv"
detail_path = out / "gpuflux_multi_model_placement_detail.csv"
pd.DataFrame(records).to_csv(summary_path, index=False)
pd.DataFrame(details).to_csv(detail_path, index=False)
print("GPUFLUX — MILESTONE 26 MULTI-MODEL PLACEMENT")
print(pd.DataFrame(records).to_string(index=False))
print(f"Saved: {summary_path}")
print(f"Saved: {detail_path}")
