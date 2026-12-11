# GPUFlux simulator core

This package contains the first reusable extraction of the simulator developed
in the Kaggle notebook.

## Modules

- `config.py`: validated simulator and workload configuration.
- `experiments.py`: named, validated static and reactive policy configurations.
- `models.py`: inference request data structure.
- `events.py`: deterministic discrete-event event queue.
- `cluster.py`: GPU state, model residency and transactional LRU eviction.
- `queues.py`: per-model FIFO queues.
- `scheduler.py`: static, reactive, and warm-replica scheduling policies.
- `workloads.py`: reproducible synthetic Poisson arrivals and burst scenarios.
- `runner.py`: warm-replica and online threshold scale-up simulation runners.

## Named comparison policies

The experiment specifications define three matched-policy configurations:

1. `static_6gpu_baseline`: six GPUs are resident for the full run.
2. `static_9gpu_reference`: nine GPUs are resident from the beginning.
3. `reactive_6_to_9gpu`: starts with the six-GPU placement and adds three
   GPUs after two consecutive ten-second arrival windows each meet the
   configured threshold of 63 requests.

The specifications validate model coverage, GPU ID bounds, non-overlapping
initial/additional GPU sets, and per-GPU model-memory fit against a supplied
simulation configuration and workload set. The reactive detector remains
reactive; these definitions do not introduce forecasting.

## Important modelling assumptions

The initial simulator is intentionally simplified:

1. One active request per GPU; no batching or concurrent GPU streams.
2. Model memory footprints and GPU memory capacity are configurable assumptions.
3. Model-load delay is represented as a fixed configured duration.
4. Request arrivals are generated synthetically unless a future adapter explicitly
   labels and documents trace-derived inputs.
5. The online scale-up policy is a **reactive threshold detector**, not yet a
   predictive demand scheduler. GPU provisioning delay is currently assumed
   instantaneous; the configured delay represents model loading/readiness.
6. Allocated GPU-seconds are simulator capacity-time, not physical energy,
   measured GPU consumption, or cloud billing.

These limitations must accompany results until the model is extended and
validated against real serving measurements.
