"""Shared-workload orchestration for comparable GPUFlux experiments."""

from dataclasses import replace

from .events import EventEngine
from .experiments import DEFAULT_EXPERIMENTS
from .runner import (
    run_warm_policy_simulation,
    run_threshold_scale_up_simulation,
)
from .scheduler import StaticReplicaScheduler


def run_experiment_suite(
    config,
    workloads,
    requests,
    experiments=DEFAULT_EXPERIMENTS,
):
    """Run multiple policies against the same independently replayed workload.

    Requests are generated once outside this function. Each experiment receives
    fresh request objects and a fresh event engine, preserving identical
    workload characteristics without sharing mutable simulation state.

    Returns a list of metric dictionaries, one per experiment.
    """
    if not requests:
        raise ValueError("The shared request workload cannot be empty")

    experiments = tuple(experiments)
    if not experiments:
        raise ValueError("At least one experiment must be provided")

    names = [experiment.name for experiment in experiments]
    if len(names) != len(set(names)):
        raise ValueError("Experiment names must be unique")

    for request_id, request in requests.items():
        if request_id != request.request_id:
            raise ValueError(
                "Request dictionary keys must match request.request_id"
            )

    results = []

    for experiment in experiments:
        target_gpu_ids = experiment.target_gpu_ids

        # GPU IDs must represent a contiguous cluster starting at zero.
        expected_gpu_ids = frozenset(range(len(target_gpu_ids)))
        if target_gpu_ids != expected_gpu_ids:
            raise ValueError(
                f"{experiment.name} must use contiguous GPU IDs starting at zero"
            )

        # Each experiment gets the number of GPUs it actually targets.
        experiment_config = replace(
            config,
            num_gpus=len(target_gpu_ids),
        )

        experiment.validate_for(experiment_config, workloads)

        # Clone requests so simulation timestamps and GPU assignments
        # cannot leak from one policy into another.
        experiment_requests = {
            request_id: replace(request)
            for request_id, request in requests.items()
        }

        # Reconstruct the same arrival stream using a fresh event engine.
        engine = EventEngine()
        for request in experiment_requests.values():
            engine.schedule(
                request.arrival_time,
                "request_arrival",
                request,
            )

        if experiment.policy_type == "static_replica":
            scheduler = StaticReplicaScheduler(
                experiment.initial_placement
            )

            metrics, _, _ = run_warm_policy_simulation(
                engine,
                experiment_requests,
                experiment_config,
                scheduler,
                workloads,
                experiment.initial_placement,
            )

        elif experiment.policy_type == "reactive_threshold":
            metrics, _, _, _ = run_threshold_scale_up_simulation(
                engine=engine,
                requests=experiment_requests,
                config=experiment_config,
                workloads=workloads,
                initial_placement=experiment.initial_placement,
                additional_replicas=experiment.additional_replicas,
                window_seconds=experiment.window_seconds,
                arrival_threshold=experiment.arrival_threshold,
                consecutive_windows=experiment.consecutive_windows,
                require_scale_up=experiment.require_scale_up,
            )

        else:
            raise ValueError(
                f"Unsupported policy type: {experiment.policy_type}"
            )

        metrics.update({
            "experiment_name": experiment.name,
            "policy_type": experiment.policy_type,
            "random_seed": config.random_seed,
            "workload_requests": len(requests),
        })

        results.append(metrics)

    return results
