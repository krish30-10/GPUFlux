"""GPUFlux research simulator package.

The initial implementation is a discrete-event simulator. Workload arrival and
service parameters are configurable and synthetic unless explicitly labelled
otherwise by the caller.
"""

from .config import SimulationConfig, WorkloadSpec
from .experiments import (
    ExperimentSpec,
    DEFAULT_EXPERIMENTS,
    STATIC_6GPU_BASELINE,
    STATIC_9GPU_REFERENCE,
    REACTIVE_6_TO_9GPU,
    get_experiment,
)
from .models import InferenceRequest
from .demand import DemandForecasterConfig, ModelDemandForecaster
from .reconciler import GPUFluxReconciler, ReconcileAction, ReconcileResult
from .nvml import NvmlTelemetryCollector, NvidiaDeviceTelemetry
from .orchestration import (
    GPUFluxOrchestrator,
    GPUState,
    ModelProfile,
    ModelDemandForecast,
    OrchestrationConfig,
    OrchestrationPlan,
    ReplicaMigration,
)
from .events import EventEngine, SimulationEvent
from .cluster import ManagedGPUDevice, ManagedGPUCluster
from .queues import RequestQueueManager
from .workloads import generate_constant_requests, generate_single_burst_requests
from .runner import (
    run_warm_policy_simulation,
    run_threshold_scale_up_simulation,
    run_policy_comparison,
)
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
    "SimulationConfig", "WorkloadSpec", "ExperimentSpec",
    "DEFAULT_EXPERIMENTS", "STATIC_6GPU_BASELINE",
    "STATIC_9GPU_REFERENCE", "REACTIVE_6_TO_9GPU", "get_experiment",
    "InferenceRequest", "EventEngine", "SimulationEvent",
    "GPUFluxOrchestrator", "GPUState", "ModelProfile",
    "ModelDemandForecast", "OrchestrationConfig", "OrchestrationPlan",
    "ReplicaMigration", "DemandForecasterConfig", "ModelDemandForecaster",
    "GPUFluxReconciler", "ReconcileAction", "ReconcileResult",
    "NvmlTelemetryCollector", "NvidiaDeviceTelemetry",
    "VLLMModelSpec", "VLLMRuntimeAdapter",
    "VLLMRequestGateway", "PredictiveControlLoop", "PredictiveControlScheduler",
    "ManagedGPUDevice", "ManagedGPUCluster",
    "RequestQueueManager", "SchedulerDecision",
    "StaticScheduler", "ReactiveScheduler", "GPUFluxScheduler",
    "StaticReplicaScheduler", "ReactiveReplicaScheduler",
    "create_warm_cluster", "peek_schedulable_request",
    "remove_queued_request", "generate_constant_requests",
    "generate_single_burst_requests", "run_warm_policy_simulation",
    "run_threshold_scale_up_simulation", "run_policy_comparison",
]

from .vllm_runtime import VLLMModelSpec, VLLMRuntimeAdapter
from .gateway import VLLMRequestGateway, PredictiveControlLoop
from .control_scheduler import PredictiveControlScheduler
