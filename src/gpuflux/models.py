"""Core request data structures."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class InferenceRequest:
    request_id: str
    workload_id: str
    model_id: str
    arrival_time: float
    service_time_seconds: float
    priority: int
    slo_seconds: float
    data_source: str = "synthetic"
    start_time: Optional[float] = None
    dispatch_time: Optional[float] = None
    completion_time: Optional[float] = None
    assigned_gpu_id: Optional[int] = None

    @property
    def deadline_time(self) -> float:
        return self.arrival_time + self.slo_seconds
