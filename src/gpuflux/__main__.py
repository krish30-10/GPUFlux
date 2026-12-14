"""Run a small smoke experiment: python -m src.gpuflux."""

from copy import deepcopy

from .config import SimulationConfig, DEFAULT_WORKLOADS
from .scheduler import StaticReplicaScheduler
from .workloads import generate_constant_requests
from .runner import run_warm_policy_simulation


def main():
    config = SimulationConfig(
        duration_hours=1,
        num_gpus=6,
        gpu_memory_capacity_gb=24.0,
        random_seed=42,
    )
    placement = {
        "model_A": [0, 1, 2],
        "model_C": [0, 1, 2],
        "model_B": [3, 4, 5],
    }
    engine, requests = generate_constant_requests(
        config, DEFAULT_WORKLOADS
    )
    policy = StaticReplicaScheduler(placement)
    metrics, _, _ = run_warm_policy_simulation(
        engine, requests, config, policy, DEFAULT_WORKLOADS, placement
    )
    print("GPUFlux smoke experiment")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
