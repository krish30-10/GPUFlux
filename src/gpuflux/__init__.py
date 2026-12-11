"""GPUFlux research simulator package.

The initial implementation is a discrete-event simulator. Workload arrival and
service parameters are configurable and synthetic unless explicitly labelled
otherwise by the caller.
"""

from .config import SimulationConfig, WorkloadSpec
from .models import InferenceRequest
from .events import EventEngine, SimulationEvent
from .cluster import ManagedGPUDevice, ManagedGPUCluster
from .queues import RequestQueueManager
from .scheduler import (
    SchedulerDecision,
    StaticScheduler,
    ReactiveScheduler,
    GPUFluxScheduler,
    StaticReplicaScheduler,
    ReactiveReplicaScheduler,
    create_warm_cluster,
    peek_schedulable_request,
    remove_queued_request,
)

__all__ = [
    "SimulationConfig", "WorkloadSpec", "InferenceRequest",
    "EventEngine", "SimulationEvent",
    "ManagedGPUDevice", "ManagedGPUCluster",
    "RequestQueueManager", "SchedulerDecision",
    "StaticScheduler", "ReactiveScheduler", "GPUFluxScheduler",
    "StaticReplicaScheduler", "ReactiveReplicaScheduler",
    "create_warm_cluster", "peek_schedulable_request",
    "remove_queued_request",
]
