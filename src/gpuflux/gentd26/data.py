"""Validated 57-second GenTD26 workload reconstruction (notebook cell 730)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

SOURCE_FILES = {
    "qps":"qps.csv", "queue":"queue_size_raw_anon.csv",
    "queue_rt":"queue_rt_raw_anon.csv", "gpu":"pod_gpu_duty_cycle_anon.csv",
    "memory":"pod_gpu_memory_used_bytes_anon.csv", "model":"model_predict_data_anon.csv",
    "pipeline":"pipeline_inference_data_anon.csv",
    "loading":"basemodel_update_latency_anon.csv",
}

def reconstruct_workload_trace(data_dir, output_dir=None, interval_seconds=57):
    """Load eight upstream CSVs and reconstruct the canonical time-bin trace.

    Missing telemetry remains NaN. Only absent QPS request categories become
    zero, matching the notebook's explicit demand aggregation.
    """
    root=Path(data_dir)
    missing=[f for f in SOURCE_FILES.values() if not (root/f).is_file()]
    if missing: raise FileNotFoundError(f"Missing GenTD26 CSV inputs in {root}: {missing}")
    if interval_seconds <= 0: raise ValueError("interval_seconds must be positive")
    frames={k:pd.read_csv(root/v) for k,v in SOURCE_FILES.items()}
    for key,df in frames.items():
        required={"timestamp_anon","value"} | ({"request_type"} if key=="qps" else set())
        absent=required.difference(df.columns)
        if absent: raise ValueError(f"{SOURCE_FILES[key]} missing columns: {sorted(absent)}")
    origin=min(pd.to_numeric(frames[k]["timestamp_anon"],errors="coerce").min()
               for k in ("qps","queue","gpu","memory"))
    if not np.isfinite(origin): raise ValueError("No valid source timestamps")
    def prepare(df):
        x=df.copy()
        x["timestamp_anon"]=pd.to_numeric(x["timestamp_anon"],errors="coerce")
        x["value"]=pd.to_numeric(x["value"],errors="coerce")
        x=x.dropna(subset=["timestamp_anon","value"])
        x["time_bin"]=origin+np.floor((x["timestamp_anon"]-origin)/interval_seconds)*interval_seconds
        return x
    qps=prepare(frames["qps"])
    demand=qps.groupby(["time_bin","request_type"])["value"].sum().unstack(fill_value=0)
    api_col=next((c for c in demand.columns if "API" in str(c)),None)
    gen_col=next((c for c in demand.columns if "Generative" in str(c)),None)
    demand["api_qps"]=demand[api_col] if api_col is not None else 0
    demand["generative_qps"]=demand[gen_col] if gen_col is not None else 0
    demand["total_qps"]=demand["api_qps"]+demand["generative_qps"]
    queue,queue_rt,gpu,memory,model,pipeline,loading=(prepare(frames[k]) for k in
        ("queue","queue_rt","gpu","memory","model","pipeline","loading"))
    q=queue.groupby("time_bin").agg(queue_mean=("value","mean"),queue_max=("value","max"))
    qr=queue_rt.groupby("time_bin").agg(queue_latency_mean=("value","mean"),
        queue_latency_p95=("value",lambda s:s.quantile(.95)))
    ga={"gpu_util_mean":("value","mean"),"gpu_util_p95":("value",lambda s:s.quantile(.95)),
        "gpu_util_max":("value","max")}
    if "container_ip" in gpu: ga["active_container_count"]=("container_ip","nunique")
    g=gpu.groupby("time_bin").agg(**ga)
    m=memory.groupby("time_bin").agg(gpu_memory_mean_bytes=("value","mean"),
        gpu_memory_total_bytes=("value","sum"),gpu_memory_p95_bytes=("value",lambda s:s.quantile(.95)))
    ml=model.groupby("time_bin").agg(model_latency_mean_ms=("value","mean"),
        model_latency_p95_ms=("value",lambda s:s.quantile(.95)))
    pl=pipeline.groupby("time_bin").agg(pipeline_latency_mean_ms=("value","mean"),
        pipeline_latency_p95_ms=("value",lambda s:s.quantile(.95)))
    trace=pd.concat([demand,q,qr,g,m,ml,pl],axis=1).sort_index()
    trace.index.name="time_bin"
    if output_dir is not None:
        out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
        trace.to_csv(out/"genTD26_validated_workload.csv",index_label="time_bin")
        trace.corr(method="spearman").to_csv(out/"genTD26_correlation.csv")
        (out/"reconstruction_metadata.json").write_text(json.dumps({
            "dataset":"Alibaba cluster-trace-v2026-GenAI","sampling_interval_seconds":interval_seconds,
            "origin_timestamp":float(origin),"rows":len(trace),"columns":list(trace.columns),
            "missing_values":{k:int(v) for k,v in trace.isna().sum().items()}},indent=2))
    return trace
