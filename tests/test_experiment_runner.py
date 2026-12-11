"""Tests for shared-workload experiment orchestration."""

import pytest

from src.gpuflux.config import DEFAULT_WORKLOADS, SimulationConfig
from src.gpuflux.experiment_runner import run_experiment_suite
from src.gpuflux.experiments import DEFAULT_EXPERIMENTS
from src.gpuflux.models import InferenceRequest


def make_shared_workload():
    """Create two qualifying arrival windows for the reactive detector."""
    requests = {}

    for window_start in (1.0, 11.0):
        for i in range(63):
            request_id = f"R{len(requests) + 1:04d}"

            request = InferenceRequest(
                request_id=request_id,
                workload_id="workload_A",
                model_id="model_A",
                arrival_time=window_start + i * 0.1,
                service_time_seconds=0.01,
                priority=1,
                slo_seconds=2.0,
                data_source="synthetic",
            )

            requests[request_id] = request

    return requests


def test_experiment_suite_runs_all_three_policies():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24.0,
        model_load_time_seconds=5.0,
        random_seed=42,
    )

    requests = make_shared_workload()

    results = run_experiment_suite(
        config=config,
        workloads=DEFAULT_WORKLOADS,
        requests=requests,
    )

    assert len(results) == 3

    assert [r["experiment_name"] for r in results] == [
        "static_6gpu_baseline",
        "static_9gpu_reference",
        "reactive_6_to_9gpu",
    ]

    for result in results:
        assert result["total_requests"] == 126
        assert result["completed_requests"] == 126
        assert result["completion_rate_pct"] == 100.0
        assert result["random_seed"] == 42
        assert result["workload_requests"] == 126


def test_reactive_experiment_detects_and_completes_scale_up():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24.0,
        model_load_time_seconds=5.0,
    )

    results = run_experiment_suite(
        config=config,
        workloads=DEFAULT_WORKLOADS,
        requests=make_shared_workload(),
    )

    reactive = next(
        r for r in results
        if r["policy_type"] == "reactive_threshold"
    )

    assert reactive["detection_time_sec"] == 20.0
    assert reactive["scale_up_ready_time_sec"] == 25.0
    assert reactive["initial_gpu_count"] == 6
    assert reactive["target_gpu_count"] == 9
    assert reactive["additional_model_load_count"] == 5


def test_original_requests_remain_unchanged():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24.0,
        model_load_time_seconds=5.0,
    )

    requests = make_shared_workload()

    original_state = {
        request_id: (
            request.arrival_time,
            request.service_time_seconds,
            request.start_time,
            request.dispatch_time,
            request.completion_time,
            request.assigned_gpu_id,
        )
        for request_id, request in requests.items()
    }

    run_experiment_suite(
        config=config,
        workloads=DEFAULT_WORKLOADS,
        requests=requests,
    )

    final_state = {
        request_id: (
            request.arrival_time,
            request.service_time_seconds,
            request.start_time,
            request.dispatch_time,
            request.completion_time,
            request.assigned_gpu_id,
        )
        for request_id, request in requests.items()
    }

    assert original_state == final_state


def test_experiment_suite_rejects_empty_workload():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24.0,
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        run_experiment_suite(
            config=config,
            workloads=DEFAULT_WORKLOADS,
            requests={},
        )


def test_experiment_suite_rejects_duplicate_experiment_names():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24.0,
    )

    with pytest.raises(ValueError, match="unique"):
        run_experiment_suite(
            config=config,
            workloads=DEFAULT_WORKLOADS,
            requests=make_shared_workload(),
            experiments=(
                DEFAULT_EXPERIMENTS[0],
                DEFAULT_EXPERIMENTS[0],
            ),
        )
