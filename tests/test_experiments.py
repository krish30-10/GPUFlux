"""Checks for named experiment specifications."""

import pytest

from src.gpuflux.config import DEFAULT_WORKLOADS, SimulationConfig
from src.gpuflux.experiments import (
    DEFAULT_EXPERIMENTS,
    REACTIVE_6_TO_9GPU,
    STATIC_6GPU_BASELINE,
    STATIC_9GPU_REFERENCE,
    ExperimentSpec,
    get_experiment,
)


def test_default_experiments_define_the_three_comparison_policies():
    assert [item.name for item in DEFAULT_EXPERIMENTS] == [
        "static_6gpu_baseline",
        "static_9gpu_reference",
        "reactive_6_to_9gpu",
    ]
    assert STATIC_6GPU_BASELINE.policy_type == "static_replica"
    assert STATIC_9GPU_REFERENCE.policy_type == "static_replica"
    assert REACTIVE_6_TO_9GPU.policy_type == "reactive_threshold"
    assert len(STATIC_6GPU_BASELINE.initial_gpu_ids) == 6
    assert len(STATIC_9GPU_REFERENCE.initial_gpu_ids) == 9
    assert len(REACTIVE_6_TO_9GPU.initial_gpu_ids) == 6
    assert len(REACTIVE_6_TO_9GPU.target_gpu_ids) == 9


def test_default_experiments_validate_against_their_cluster_configs():
    six_gpu = SimulationConfig(num_gpus=6, gpu_memory_capacity_gb=24)
    nine_gpu = SimulationConfig(num_gpus=9, gpu_memory_capacity_gb=24)

    STATIC_6GPU_BASELINE.validate_for(six_gpu, DEFAULT_WORKLOADS)
    STATIC_9GPU_REFERENCE.validate_for(nine_gpu, DEFAULT_WORKLOADS)
    REACTIVE_6_TO_9GPU.validate_for(nine_gpu, DEFAULT_WORKLOADS)


def test_experiment_placements_are_read_only():
    with pytest.raises(TypeError):
        STATIC_6GPU_BASELINE.initial_placement["model_A"] = (0,)


def test_static_experiment_rejects_additional_replicas():
    with pytest.raises(ValueError, match="Static experiments"):
        ExperimentSpec(
            name="invalid_static",
            policy_type="static_replica",
            initial_placement={"A": (0,)},
            additional_replicas={"A": (1,)},
        )


def test_reactive_experiment_requires_additional_replicas():
    with pytest.raises(ValueError, match="must define additional replicas"):
        ExperimentSpec(
            name="invalid_reactive",
            policy_type="reactive_threshold",
            initial_placement={"A": (0,)},
        )


def test_experiment_rejects_overlapping_initial_and_additional_gpu_sets():
    with pytest.raises(ValueError, match="must not overlap"):
        ExperimentSpec(
            name="overlap",
            policy_type="reactive_threshold",
            initial_placement={"A": (0,)},
            additional_replicas={"A": (0, 1)},
        )


def test_experiment_validation_checks_gpu_bounds_and_memory_capacity():
    with pytest.raises(ValueError, match="outside the configured cluster"):
        STATIC_9GPU_REFERENCE.validate_for(
            SimulationConfig(num_gpus=8, gpu_memory_capacity_gb=24),
            DEFAULT_WORKLOADS,
        )

    with pytest.raises(ValueError, match="exceeding"):
        STATIC_6GPU_BASELINE.validate_for(
            SimulationConfig(num_gpus=6, gpu_memory_capacity_gb=19),
            DEFAULT_WORKLOADS,
        )


def test_get_experiment_returns_named_configuration():
    assert get_experiment("reactive_6_to_9gpu") is REACTIVE_6_TO_9GPU
    with pytest.raises(KeyError, match="Unknown GPUFlux experiment"):
        get_experiment("not-a-policy")
