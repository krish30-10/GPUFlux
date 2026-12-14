import pytest

from gpuflux.policies import Forecast, Observation, PolicyConfig, replay_policy


def observations():
    return [Observation(i * 3600, x) for i, x in enumerate([20, 20, 90, 90, 20, 20, 20])]


def config(**kwargs):
    return PolicyConfig(min_gpus=2, max_gpus=10, reference_gpus=6,
                        target_sm_fraction=0.6, **kwargs)


def test_static_is_fixed_and_does_not_claim_serving_metrics():
    rows = replay_policy(observations(), config(), policy="static")
    assert {r["allocated_gpus"] for r in rows} == {6}
    assert all("latency" not in r and "slo" not in r for r in rows)


def test_reactive_uses_previous_observation_and_waits_for_scale_up():
    rows = replay_policy(observations(), config(), policy="reactive")
    assert rows[2]["allocated_gpus"] == 2  # previous low-pressure decision completes
    assert rows[4]["allocated_gpus"] == 2  # high-pressure scale-up pending
    assert rows[5]["allocated_gpus"] == 9  # scale-up completes


def test_predictive_uses_only_forecasts_available_before_decision():
    obs = observations()
    forecasts = [
        Forecast(target_time_s=o.time_s,
                 issued_time_s=obs[i - 1].time_s,
                 sm_util_percent=(90 if i == 4 else o.sm_util_percent))
        for i, o in enumerate(obs) if i > 0
    ]
    rows = replay_policy(obs, config(), policy="predictive", forecasts=forecasts)
    assert rows[2]["allocated_gpus"] == 2
    assert rows[4]["event"] == "scale_requested"
    assert rows[5]["allocated_gpus"] == 9


def test_future_information_is_rejected():
    obs = observations()
    forecasts = [
        Forecast(o.time_s, obs[i - 1].time_s + 1, 50)
        for i, o in enumerate(obs) if i > 0
    ]
    with pytest.raises(ValueError, match="unavailable"):
        replay_policy(obs, config(), policy="predictive", forecasts=forecasts)


def test_memory_floor_and_capacity_bounds():
    cfg = PolicyConfig(2, 10, 6, memory_floor_gpus=5)
    rows = replay_policy(observations(), cfg, policy="reactive")
    assert min(r["allocated_gpus"] for r in rows) >= 5


def test_nonchronological_and_irregular_trace_rejected():
    with pytest.raises(ValueError, match="chronological"):
        replay_policy([Observation(1, 10), Observation(1, 20)], config(), policy="static")
    with pytest.raises(ValueError, match="fixed cadence"):
        replay_policy([Observation(0, 10), Observation(1, 20), Observation(3, 20)],
                      config(), policy="static")
