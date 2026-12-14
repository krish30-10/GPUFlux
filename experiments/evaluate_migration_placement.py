"""Milestone 28: migration-aware placement sensitivity."""
from pathlib import Path
import pandas as pd
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig
from gpuflux.migration_placement import simulate_migration_placement, summarize_migration_placement

MODELS = [ModelSpec("chat", 20, 4), ModelSpec("embedding", 10, 6),
          ModelSpec("reranker", 15, 3)]
BASE = [
 {"chat":2,"embedding":2,"reranker":0}, {"chat":4,"embedding":2,"reranker":0},
 {"chat":8,"embedding":2,"reranker":0}, {"chat":8,"embedding":8,"reranker":3},
 {"chat":4,"embedding":8,"reranker":6}, {"chat":2,"embedding":4,"reranker":6},
 {"chat":2,"embedding":2,"reranker":3}, {"chat":6,"embedding":6,"reranker":3},
] * 3
CAPACITIES = {"tight_memory": PlacementConfig(4,30),
              "roomier_memory": PlacementConfig(4,40)}
FORECASTS = {"perfect":1.0, "underforecast_25pct":0.75, "overforecast_25pct":1.25}
summaries, details = [], []
for capacity_name, config in CAPACITIES.items():
 for scenario, factor in FORECASTS.items():
  steps = [MultiModelStep(d, {k:v*factor for k,v in BASE[(i+1)%len(BASE)].items()})
           for i,d in enumerate(BASE)]
  for delay in (0,1,2):
   for policy in ("reactive","predictive","static"):
    rows = simulate_migration_placement(MODELS,steps,config,policy=policy,
                                        load_delay_steps=delay)
    summaries.append({"capacity_scenario":capacity_name,"forecast_scenario":scenario,
      "load_delay_steps":delay,"policy":policy,"gpu_count":config.gpu_count,
      "gpu_memory_gib":config.gpu_memory_gib,**summarize_migration_placement(rows)})
    for row in rows:
     details.append({"capacity_scenario":capacity_name,"forecast_scenario":scenario,
       **{k:v for k,v in row.items() if k not in {"serving_placement","requested_placement",
       "memory_used_gib_by_gpu","transient_memory_gib_by_gpu","demand_by_model",
       "served_by_model","shortfall_by_model"}}})
out=Path("/kaggle/working")
summary_path=out/"gpuflux_migration_placement_summary.csv"
detail_path=out/"gpuflux_migration_placement_detail.csv"
summary_df=pd.DataFrame(summaries); detail_df=pd.DataFrame(details)
summary_df.to_csv(summary_path,index=False); detail_df.to_csv(detail_path,index=False)
print("GPUFLUX — MILESTONE 28 MIGRATION-AWARE PLACEMENT")
print(summary_df.to_string(index=False))
print(f"Saved: {summary_path}"); print(f"Saved: {detail_path}")
