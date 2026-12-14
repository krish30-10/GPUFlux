"""Run extracted V2 hybrid-forecast scheduling on a prediction CSV."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from gpuflux.gentd26.forecasting import build_hybrid_forecast, adaptive_bias_correction
from gpuflux.gentd26.scheduling import simulate_v2

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--thresholds",type=float,nargs="+",default=[30,40,50,60,70])
    parser.add_argument("--delays",type=int,nargs="+",default=[0,1,2,3])
    args=parser.parse_args()
    frame=pd.read_csv(args.predictions).sort_values("time_bin").reset_index(drop=True)
    required={"time_bin","actual_gpu_p95","p95_ewma","p95_gpuflux_predictive"}
    missing=required.difference(frame.columns)
    if missing: raise ValueError(f"Prediction file missing columns: {sorted(missing)}")
    if frame.time_bin.duplicated().any(): raise ValueError("time_bin must be unique")
    actual=frame.actual_gpu_p95.to_numpy(dtype=float)
    hybrid=build_hybrid_forecast(frame)
    corrected=adaptive_bias_correction(actual,hybrid)
    results=[]; traces=[]
    for threshold in args.thresholds:
        for delay in args.delays:
            metrics,replicas,capacity=simulate_v2(actual,corrected,threshold,delay)
            results.append(metrics)
            traces.append(pd.DataFrame({"time_bin":frame.time_bin,"actual_gpu_p95":actual,
                "hybrid_forecast":hybrid,"corrected_forecast":corrected,"threshold":threshold,
                "delay_intervals":delay,"allocated_replicas":replicas,"allocated_capacity":capacity,
                "underprovisioned":actual>capacity}))
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/"v2_scheduling_results.csv",index=False)
    pd.concat(traces,ignore_index=True).to_csv(out/"v2_decision_trace.csv",index=False)
    pd.DataFrame({"actual_gpu_p95":actual,"hybrid_forecast":hybrid,
                  "corrected_forecast":corrected}).to_csv(out/"v2_forecasts.csv",index=False)
    print(f"Wrote {len(results)} configurations to {out}")

if __name__=="__main__": main()
