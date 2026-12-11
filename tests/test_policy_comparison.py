"""End-to-end tests for matched policy comparisons."""

import pytest

from src.gpuflux.config import DEFAULT_WORKLOADS, SimulationConfig
from src.gpuflux.experiments import DEFAULT_EXPERIMENTS
from src.gpuflux.models import InferenceRequest
from src.gpuflux.runner import run_policy_comparison


def make_shared_stream():
    requests = {}
    counter = 0
    model_ids = ["model_A", "model_B", "model_C"]

    # Two consecutive high-arrival windows trigger the configured detector.
    for start in (0.1, 10.1):
        for index in range(63):
            counter += 1
            model_id = model_ids[index % len(model_ids)]
            workload = next(w for w in DEFAULT_WORKLOADS if w.model_id == model_id)
            request = InferenceRequest(
                request_id=f"SHARED_{counter:04d}",
                workload_id=workload.workload_id,
                model_id=model_id,
                arrival_time=start + index * 0.15,
                service_time_seconds=0.2,
                priority=workload.priority,
                slo_seconds=workload.slo_seconds,
                data_source="synthetic",
            )
            requests[request.request_id] = request

    # Keep demand active after the reactive replicas become ready at t=25s.
    for index in range(15):
        counter += 1
        model_id = model_ids[index % len(model_ids)]
        workload = next(w for w in DEFAULT_WORKLOADS if w.model_id == model_id)
        request = InferenceRequest(
            request_id=f"SHARED_{counter:04d}",
            workload_id=workload.workload_id,
            model_id=model_id,
            arrival_time=30.0 + index * 0.5,
            service_time_seconds=0.2,
            priority=workload.priority,
            slo_seconds=workload.slo_seconds,
            data_source="synthetic",
        )
        requests[request.request_id] = request

    return requests


def test_policy_comparison_runs_all_policies_on_one_unchanged_stream():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24,
        model_load_time_seconds=5,
    )
    source = make_shared_stream()
    original_runtime_fields = {
        request_id: (
            request.start_time,
            request.dispatch_time,
            request.completion_time,
            request.assigned_gpu_id,
        )
        for request_id, request in source.items()
    }

    result = run_policy_comparison(
        config,
        DEFAULT_WORKLOADS,
        source,
        scenario_name="unit_test_burst",
        workload_seed=123,
    )

    assert len(result["summary"]) == 3
    assert set(result["runs"]) == {
        "static_6gpu_baseline",
        "static_9gpu_reference",
        "reactive_6_to_9gpu",
    }
    assert result["provenance"]["request_count"] == len(source)
    assert result["provenance"]["workload_seed"] == 123

    fingerprints = {
        row["request_stream_sha256"] for row in result["summary"]
    }
    assert fingerprints == {result["provenance"]["request_stream_sha256"]}

    for row in result["summary"]:
        assert row["completed_requests"] == len(source)
        assert row["completion_rate_pct"] == 100.0
        assert row["total_accounted_gpu_seconds"] == pytest.approx(
            row["allocated_gpu_seconds"] + row["startup_warmup_gpu_seconds"]
        )
        assert row["total_accounted_gpu_seconds_per_request"] == pytest.approx(
            row["total_accounted_gpu_seconds"] / len(source)
        )

    # The caller's source requests must remain untouched by policy simulations.
    assert original_runtime_fields == {
        request_id: (
            request.start_time,
            request.dispatch_time,
            request.completion_time,
            request.assigned_gpu_id,
        )
        for request_id, request in source.items()
    }


def test_policy_comparison_uses_expected_gpu_accounting_and_reactive_timing():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24,
        model_load_time_seconds=5,
    )
    result = run_policy_comparison(
        config, DEFAULT_WORKLOADS, make_shared_stream()
    )
    rows = {row["policy_name"]: row for row in result["summary"]}

    assert rows["static_6gpu_baseline"]["initial_gpu_count"] == 6
    assert rows["static_9gpu_reference"]["initial_gpu_count"] == 9
    assert rows["reactive_6_to_9gpu"]["initial_gpu_count"] == 6
    assert rows["reactive_6_to_9gpu"]["target_gpu_count"] == 9
    assert rows["reactive_6_to_9gpu"]["detection_time_sec"] == 20.0
    assert rows["reactive_6_to_9gpu"]["scale_up_ready_time_sec"] == 25.0

    static6 = rows["static_6gpu_baseline"]
    static9 = rows["static_9gpu_reference"]
    assert static6["allocated_gpu_seconds"] == pytest.approx(
        6 * static6["simulation_makespan_sec"]
    )
    assert static9["allocated_gpu_seconds"] == pytest.approx(
        9 * static9["simulation_makespan_sec"]
    )


def test_policy_comparison_is_reproducible_for_same_request_stream():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=9,
        gpu_memory_capacity_gb=24,
        model_load_time_seconds=5,
    )
    source = make_shared_stream()
    first = run_policy_comparison(config, DEFAULT_WORKLOADS, source)
    second = run_policy_comparison(config, DEFAULT_WORKLOADS, source)

    for first_row, second_row in zip(first["summary"], second["summary"]):
        assert first_row == second_row


def test_policy_comparison_rejects_empty_or_duplicate_experiment_sets():
    config = SimulationConfig(duration_hours=1, num_gpus=9)
    source = make_shared_stream()

    with pytest.raises(ValueError, match="cannot be empty"):
        run_policy_comparison(config, DEFAULT_WORKLOADS, [])

    with pytest.raises(ValueError, match="names must be unique"):
        run_policy_comparison(
            config,
            DEFAULT_WORKLOADS,
            source,
            experiments=[DEFAULT_EXPERIMENTS[0], DEFAULT_EXPERIMENTS[0]],
        )
