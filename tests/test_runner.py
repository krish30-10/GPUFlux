"""Small end-to-end checks for simulator runners."""

from src.gpuflux.config import SimulationConfig, WorkloadSpec
from src.gpuflux.events import EventEngine
from src.gpuflux.models import InferenceRequest
from src.gpuflux.runner import (
    run_threshold_scale_up_simulation,
    run_warm_policy_simulation,
)
from src.gpuflux.scheduler import StaticReplicaScheduler


WORKLOADS = [
    WorkloadSpec("wa", "A", 1.0, 12.0, 0.5, 1, 2.0),
    WorkloadSpec("wb", "B", 1.0, 20.0, 0.5, 1, 4.0),
    WorkloadSpec("wc", "C", 1.0, 8.0, 0.5, 1, 3.0),
]
INITIAL = {"A": [0, 1, 2], "C": [0, 1, 2], "B": [3, 4, 5]}
ADDITIONAL = {"A": [6, 7], "C": [6, 7], "B": [8]}


def make_stream(arrival_times):
    engine = EventEngine()
    requests = {}
    lookup = {w.model_id: w for w in WORKLOADS}
    for i, (model_id, arrival) in enumerate(arrival_times, 1):
        workload = lookup[model_id]
        request = InferenceRequest(
            request_id=f"R{i}",
            workload_id=workload.workload_id,
            model_id=model_id,
            arrival_time=float(arrival),
            service_time_seconds=0.25,
            priority=1,
            slo_seconds=workload.slo_seconds,
        )
        requests[request.request_id] = request
        engine.schedule(arrival, "request_arrival", request)
    return engine, requests


def test_warm_replica_runner_completes_requests_and_respects_slos():
    config = SimulationConfig(duration_hours=1, num_gpus=9)
    engine, requests = make_stream([("A", 1), ("B", 2), ("C", 3)])
    scheduler = StaticReplicaScheduler(INITIAL)
    metrics, completed, _ = run_warm_policy_simulation(
        engine, requests, config, scheduler, WORKLOADS, INITIAL
    )
    assert len(completed) == 3
    assert metrics["completion_rate_pct"] == 100.0
    assert metrics["slo_violations"] == 0
    assert metrics["initial_model_load_count"] == 6


def test_online_scale_up_detects_two_windows_and_accounts_capacity():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        model_load_time_seconds=5.0,
    )
    # One request in each of the first two ten-second windows.
    engine, requests = make_stream([("A", 1), ("B", 11), ("A", 26)])
    metrics, completed, cluster, observed = run_threshold_scale_up_simulation(
        engine,
        requests,
        config,
        WORKLOADS,
        INITIAL,
        ADDITIONAL,
        window_seconds=10,
        arrival_threshold=1,
        consecutive_windows=2,
    )
    assert len(completed) == 3
    assert metrics["detection_time_sec"] == 20.0
    assert metrics["scale_up_ready_time_sec"] == 25.0
    assert metrics["additional_model_load_count"] == 5
    assert metrics["model_eviction_count"] == 0
    # Six GPUs for 20 seconds, nine thereafter to the last completion.
    assert metrics["allocated_gpu_seconds"] == 6 * 20 + 9 * (
        metrics["simulation_makespan_sec"] - 20
    )
    assert observed[0] == 1
    assert observed[1] == 1
    assert cluster.get_gpu(6).loaded_models["A"] == 12.0
    assert cluster.get_gpu(8).loaded_models["B"] == 20.0
