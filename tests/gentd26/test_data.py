import numpy as np
import pandas as pd
import pytest
from gpuflux.gentd26.data import reconstruct_workload_trace

def test_reconstructs_minimal_57_second_trace(tmp_path):
    pd.DataFrame({"timestamp_anon":[0,57],"value":[2,3],
        "request_type":["API Requests","Generative Requests"]}).to_csv(tmp_path/"qps.csv",index=False)
    for name,values in {
        "queue_size_raw_anon.csv":[1,2],"queue_rt_raw_anon.csv":[10,20],
        "pod_gpu_duty_cycle_anon.csv":[30,40],"pod_gpu_memory_used_bytes_anon.csv":[100,200],
        "model_predict_data_anon.csv":[50,60],"pipeline_inference_data_anon.csv":[70,80],
        "basemodel_update_latency_anon.csv":[90,100]}.items():
        pd.DataFrame({"timestamp_anon":[0,57],"value":values}).to_csv(tmp_path/name,index=False)
    result=reconstruct_workload_trace(tmp_path)
    assert len(result)==2
    assert result.iloc[0]["total_qps"]==pytest.approx(2)
    assert result.iloc[1]["total_qps"]==pytest.approx(3)

def test_missing_input_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        reconstruct_workload_trace(tmp_path)
