"""Unit tests for GPUFlux's simulator primitives."""

import pytest

from src.gpuflux.cluster import ManagedGPUDevice
from src.gpuflux.config import SimulationConfig, WorkloadSpec
from src.gpuflux.events import EventEngine
from src.gpuflux.models import InferenceRequest
from src.gpuflux.queues import RequestQueueManager


def request(request_id, model_id, arrival):
    return InferenceRequest(
        request_id=request_id,
        workload_id=f"workload_{model_id}",
        model_id=model_id,
        arrival_time=arrival,
        service_time_seconds=0.5,
        priority=1,
        slo_seconds=2.0,
    )


def test_event_engine_orders_events_and_preserves_ties():
    engine = EventEngine()
    seen = []
    engine.schedule(2, "later")
    engine.schedule(1, "first")
    engine.schedule(1, "second")
    engine.run(lambda event, _: seen.append((event.time, event.event_type)))
    assert seen == [(1.0, "first"), (1.0, "second"), (2.0, "later")]


def test_event_engine_rejects_past_events():
    engine = EventEngine()
    engine.schedule(1, "advance_clock")
    engine.run(lambda event, _: None)
    assert engine.current_time == 1.0
    with pytest.raises(ValueError):
        engine.schedule(0, "past")


def test_gpu_lru_eviction_is_transactional_when_active_model_blocks_fit():
    gpu = ManagedGPUDevice(0, 24)
    assert gpu.prepare_model("A", 12, 1) == []
    assert gpu.prepare_model("C", 8, 2) == []
    assert gpu.start_request("R1", "A", 3)
    before = gpu.snapshot()
    assert gpu.prepare_model("B", 20, 4) is None
    assert gpu.snapshot() == before
    assert gpu.complete_request("R1", 5)
    assert gpu.prepare_model("B", 20, 6) == ["C", "A"]
    assert gpu.memory_used_gb == 20


def test_queue_manager_preserves_fifo_per_model():
    queues = RequestQueueManager(["A", "B"])
    first = request("R1", "A", 1)
    second = request("R2", "A", 2)
    other = request("R3", "B", 1.5)
    queues.enqueue(first)
    queues.enqueue(second)
    queues.enqueue(other)
    assert queues.pop_next_fifo() is first
    assert queues.pop_next_fifo() is other
    assert queues.pop_next_fifo() is second


def test_queue_manager_rejects_out_of_order_enqueue():
    queues = RequestQueueManager(["A"])
    queues.enqueue(request("R2", "A", 2))
    with pytest.raises(ValueError):
        queues.enqueue(request("R1", "A", 1))


def test_config_rejects_invalid_gpu_capacity():
    with pytest.raises(ValueError):
        SimulationConfig(gpu_memory_capacity_gb=0)


def test_workload_spec_rejects_unknown_provenance():
    with pytest.raises(ValueError):
        WorkloadSpec("w", "m", 1, 4, 1, 1, 2, data_source="unknown")
