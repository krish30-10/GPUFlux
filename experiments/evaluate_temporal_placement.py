"""Milestone 27: forecast-error and model-load-delay sensitivity."""
from pathlib import Path
import pandas as pd

from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.temporal_placement import (
    simulate_temporal_placement, summarize_temporal_placement,
)

MODELS = [
    ModelSpec("chat", 20.0, 4.0),
    ModelSpec("embedding", 10.0, 6.0),
    ModelSpec("reranker", 15.0, 3.0),
]
BASE = [
    {"chat": 2, "embedding": 2, "reranker": 0},
    {"chat": 4, "embedding": 2, "reranker": 0},
    {"chat": 8, "embedding": 2, "reranker": 0},
    {"chat": 8, "embedding": 8, "reranker": 3},
    {"chat": 4, "embedding": 8, "reranker": 6},
    {"chat": 2, "embedding": 4, "reranker": 6},
    {"chat": 2, "embedding": 2, "reranker": 3},
    {"chat": 6, "embedding": 6, "reranker": 3},
] * 3
CONFIG = PlacementConfig(4, 30.0)

# Multipliers apply to next-step demand and represent controlled forecast bias.
SCENARIOS = {"perfect": 1.0, "underforecast_25pct": 0.75,
             "overforecast_25pct": 1.25}
records = []
details = []
for scenario, multiplier in SCENARIOS.items():
    steps = []
    for i, demand in enumerate(BASE):
        next_demand = BASE[(i + 1) % len(BASE)]
        forecast = {k: v * multiplier for k, v in next_demand.items()}
        steps.append(MultiModelStep(demand, forecast))
    for delay in (0, 1, 2):
        for policy in ("reactive", "predictive", "static"):
            rows = simulate_temporal_placement(
                MODELS, steps, CONFIG, policy=policy,
                load_delay_steps=delay)
            records.append({
                "forecast_scenario": scenario,
                "load_delay_steps": delay,
                "policy": policy,
                **summarize_temporal_placement(rows),
            })
            for row in rows:
                details.append({
                    "forecast_scenario": scenario,
                    "load_delay_steps": delay,
                    **{k: v for k, v in row.items()
                       if k not in {"serving_placement", "requested_placement",
                                    "memory_used_gib_by_gpu", "demand_by_model",
                                    "served_by_model", "shortfall_by_model"}},
                })

out = Path("/kaggle/working")
summary = out / "gpuflux_temporal_placement_sensitivity.csv"
detail = out / "gpuflux_temporal_placement_detail.csv"
pd.DataFrame(records).to_csv(summary, index=False)
pd.DataFrame(details).to_csv(detail, index=False)
print("GPUFLUX — MILESTONE 27 TEMPORAL PLACEMENT SENSITIVITY")
print(pd.DataFrame(records).to_string(index=False))
print(f"Saved: {summary}")
print(f"Saved: {detail}")
