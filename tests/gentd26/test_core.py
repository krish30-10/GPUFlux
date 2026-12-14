import numpy as np
import pandas as pd
import pytest
from gpuflux.gentd26.forecasting import build_hybrid_forecast, adaptive_bias_correction
from gpuflux.gentd26.scheduling import SchedulerConfig, simulate_v2
from gpuflux.gentd26.statistics import moving_block_bootstrap, holm_adjust

def test_hybrid_and_past_only_bias_correction():
    frame = pd.DataFrame({"p95_ewma":[10.,20.], "p95_gpuflux_predictive":[20.,30.]})
    np.testing.assert_allclose(build_hybrid_forecast(frame), [15.,25.])
    np.testing.assert_allclose(adaptive_bias_correction([20,30,30],[10,10,10],2,.5), [10,15,17.5])

def test_scheduler_metrics_and_bounds():
    metrics, replicas, capacity = simulate_v2([90,110],[90,110],30,0)
    np.testing.assert_array_equal(replicas,[3,4])
    np.testing.assert_array_equal(capacity,[90,120])
    assert metrics["maximum_replicas"] == 4
    assert metrics["scale_up_events"] == 2

def test_scheduler_rejects_invalid_inputs():
    with pytest.raises(ValueError): simulate_v2([1],[1,2],30)
    with pytest.raises(ValueError): SchedulerConfig(max_replicas=0)

def test_non_circular_bootstrap_and_holm():
    x=np.arange(12,dtype=float)
    a=moving_block_bootstrap(x,3,100,np.random.default_rng(7))
    b=moving_block_bootstrap(x,3,100,np.random.default_rng(7))
    np.testing.assert_array_equal(a[3],b[3])
    np.testing.assert_allclose(holm_adjust([.01,.04,.03]),[.03,.06,.06])
