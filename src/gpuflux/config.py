"""Validated configuration and workload definitions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    duration_hours: int = 24
    time_step_seconds: int = 60
    random_seed: int = 42
    num_gpus: int = 4
    gpu_memory_capacity_gb: float = 80.0
    minimum_gpu_allocation: int = 1
    maximum_gpu_allocation: int = 4
    model_load_time_seconds: float = 30.0
    default_queue_limit: int = 1000
    target_slo_seconds: float = 5.0

    def __post_init__(self):
        if self.duration_hours <= 0:
            raise ValueError("duration_hours must be positive")
        if self.time_step_seconds <= 0:
            raise ValueError("time_step_seconds must be positive")
        if self.num_gpus <= 0:
            raise ValueError("num_gpus must be positive")
        if self.gpu_memory_capacity_gb <= 0:
            raise ValueError("gpu_memory_capacity_gb must be positive")
        if self.model_load_time_seconds < 0:
            raise ValueError("model_load_time_seconds cannot be negative")
        if self.default_queue_limit <= 0:
            raise ValueError("default_queue_limit must be positive")


@dataclass(frozen=True)
class WorkloadSpec:
    workload_id: str
    model_id: str
    base_arrival_rate: float
    memory_requirement_gb: float
    service_time_seconds: float
    priority: int
    slo_seconds: float
    data_source: str = "synthetic"

    def __post_init__(self):
        if not self.workload_id or not self.model_id:
            raise ValueError("workload_id and model_id are required")
        if self.base_arrival_rate < 0:
            raise ValueError("base_arrival_rate cannot be negative")
        if self.memory_requirement_gb <= 0:
            raise ValueError("memory_requirement_gb must be positive")
        if self.service_time_seconds <= 0:
            raise ValueError("service_time_seconds must be positive")
        if self.slo_seconds <= 0:
            raise ValueError("slo_seconds must be positive")
        if self.data_source not in {"synthetic", "trace-derived", "mixed"}:
            raise ValueError(
                "data_source must be synthetic, trace-derived, or mixed"
            )


DEFAULT_WORKLOADS = (
    WorkloadSpec("workload_A", "model_A", 10.0, 12.0, 0.5, 1, 2.0),
    WorkloadSpec("workload_B", "model_B", 6.0, 20.0, 0.8, 2, 4.0),
    WorkloadSpec("workload_C", "model_C", 4.0, 8.0, 0.3, 3, 3.0),
)
