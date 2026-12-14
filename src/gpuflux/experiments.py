"""Named, validated policy configurations for comparable experiments."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .config import SimulationConfig


def _normalise_placement(placement, field_name):
    if not placement:
        raise ValueError(f"{field_name} cannot be empty")

    normalised = {}
    for model_id, gpu_ids in placement.items():
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(f"{field_name} contains an invalid model ID")
        gpu_ids = tuple(gpu_ids)
        if not gpu_ids:
            raise ValueError(f"{field_name}[{model_id!r}] cannot be empty")
        if any(not isinstance(gpu_id, int) or isinstance(gpu_id, bool) or gpu_id < 0
               for gpu_id in gpu_ids):
            raise ValueError(f"{field_name}[{model_id!r}] must contain non-negative integer GPU IDs")
        if len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError(f"{field_name}[{model_id!r}] contains duplicate GPU IDs")
        normalised[model_id] = gpu_ids
    return MappingProxyType(normalised)


@dataclass(frozen=True)
class ExperimentSpec:
    """Configuration for one policy in a matched workload experiment.

    static_replica keeps the initial placement for the full run.
    reactive_threshold begins with the initial placement and makes the
    additional replicas available after the configured arrival-window
    detector fires and the model-load delay elapses.
    """

    name: str
    policy_type: str
    initial_placement: Mapping[str, tuple[int, ...]]
    additional_replicas: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    window_seconds: int = 10
    arrival_threshold: int = 63
    consecutive_windows: int = 2
    require_scale_up: bool = True

    def __post_init__(self):
        if not self.name:
            raise ValueError("Experiment name is required")
        if self.policy_type not in {"static_replica", "reactive_threshold"}:
            raise ValueError("policy_type must be static_replica or reactive_threshold")

        initial = _normalise_placement(self.initial_placement, "initial_placement")
        additional = (
            _normalise_placement(self.additional_replicas, "additional_replicas")
            if self.additional_replicas else MappingProxyType({})
        )
        if self.policy_type == "static_replica" and additional:
            raise ValueError("Static experiments cannot define additional replicas")
        if self.policy_type == "reactive_threshold" and not additional:
            raise ValueError("Reactive experiments must define additional replicas")

        initial_gpu_ids = {gpu for ids in initial.values() for gpu in ids}
        additional_gpu_ids = {gpu for ids in additional.values() for gpu in ids}
        if initial_gpu_ids & additional_gpu_ids:
            raise ValueError("Initial and additional GPU ID sets must not overlap")
        if set(additional) - set(initial):
            raise ValueError("Additional replicas may only be defined for initially placed models")

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if self.arrival_threshold <= 0:
            raise ValueError("arrival_threshold must be positive")
        if self.consecutive_windows <= 0:
            raise ValueError("consecutive_windows must be positive")

        object.__setattr__(self, "initial_placement", initial)
        object.__setattr__(self, "additional_replicas", additional)

    @property
    def initial_gpu_ids(self):
        return frozenset(gpu for ids in self.initial_placement.values() for gpu in ids)

    @property
    def target_gpu_ids(self):
        return self.initial_gpu_ids | frozenset(
            gpu for ids in self.additional_replicas.values() for gpu in ids
        )

    def validate_for(self, config: SimulationConfig, workloads):
        """Validate GPU bounds, model coverage and per-GPU memory fit."""
        memory_by_model = {
            workload.model_id: workload.memory_requirement_gb
            for workload in workloads
        }
        expected_models = set(memory_by_model)
        if set(self.initial_placement) != expected_models:
            raise ValueError("Initial placement must cover every configured workload model")
        if set(self.additional_replicas) - expected_models:
            raise ValueError("Additional placement contains an unknown model")

        if any(gpu_id >= config.num_gpus for gpu_id in self.target_gpu_ids):
            raise ValueError("Placement references a GPU outside the configured cluster")

        models_by_gpu = {}
        for model_id, gpu_ids in self.initial_placement.items():
            for gpu_id in gpu_ids:
                models_by_gpu.setdefault(gpu_id, set()).add(model_id)
        for model_id, gpu_ids in self.additional_replicas.items():
            for gpu_id in gpu_ids:
                models_by_gpu.setdefault(gpu_id, set()).add(model_id)

        for gpu_id, model_ids in models_by_gpu.items():
            required = sum(memory_by_model[model_id] for model_id in model_ids)
            if required > config.gpu_memory_capacity_gb:
                raise ValueError(
                    f"GPU {gpu_id} requires {required:g} GB, exceeding the "
                    f"configured {config.gpu_memory_capacity_gb:g} GB capacity"
                )
        return self


STATIC_6GPU_BASELINE = ExperimentSpec(
    name="static_6gpu_baseline",
    policy_type="static_replica",
    initial_placement={
        "model_A": (0, 1, 2),
        "model_C": (0, 1, 2),
        "model_B": (3, 4, 5),
    },
)

STATIC_9GPU_REFERENCE = ExperimentSpec(
    name="static_9gpu_reference",
    policy_type="static_replica",
    initial_placement={
        "model_A": (0, 1, 2, 3, 4),
        "model_C": (0, 1, 2, 3, 4),
        "model_B": (5, 6, 7, 8),
    },
)

REACTIVE_6_TO_9GPU = ExperimentSpec(
    name="reactive_6_to_9gpu",
    policy_type="reactive_threshold",
    initial_placement={
        "model_A": (0, 1, 2),
        "model_C": (0, 1, 2),
        "model_B": (3, 4, 5),
    },
    additional_replicas={
        "model_A": (6, 7),
        "model_C": (6, 7),
        "model_B": (8,),
    },
    window_seconds=10,
    arrival_threshold=63,
    consecutive_windows=2,
)

DEFAULT_EXPERIMENTS = (
    STATIC_6GPU_BASELINE,
    STATIC_9GPU_REFERENCE,
    REACTIVE_6_TO_9GPU,
)


def get_experiment(name):
    """Return a named default experiment or raise KeyError."""
    for experiment in DEFAULT_EXPERIMENTS:
        if experiment.name == name:
            return experiment
    raise KeyError(f"Unknown GPUFlux experiment: {name}")
