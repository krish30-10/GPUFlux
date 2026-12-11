# GPUFlux Architecture

## Current prototype boundary

The first reusable implementation is a discrete-event simulator. It is not a
production inference server, and the current online scale-up controller is
reactive threshold-based. The forecasting work in the research notebook is not
yet connected to the GPU replica scale-up decision.

## Component flow

```mermaid
flowchart TD
    A[Workload input] --> B[Request generator / trace adapter]
    B --> C[Discrete-event engine]
    C --> D[Per-model FIFO queues]
    D --> E[Scheduling policy]
    E --> F[GPU cluster and model replicas]
    F --> G[Request completion events]
    G --> H[Metrics and experiment results]
    H --> I[Policy evaluation]
    I -. future feedback .-> E
    J[Demand forecast] -. not yet integrated .-> E
```

## Implemented components

| Component | Module | Responsibility |
|---|---|---|
| Configuration | `src/gpuflux/config.py` | Simulation settings and workload assumptions |
| Experiment specifications | `src/gpuflux/experiments.py` | Named, validated policy placements and detector settings |
| Request model | `src/gpuflux/models.py` | Arrival, service, priority and SLO attributes |
| Event engine | `src/gpuflux/events.py` | Chronological discrete-event processing |
| GPU state | `src/gpuflux/cluster.py` | Memory, model residency, active request and LRU eviction |
| Queues | `src/gpuflux/queues.py` | Per-model FIFO queue management |
| Scheduling | `src/gpuflux/scheduler.py` | Static, reactive and resident-replica routing |
| Workload generation | `src/gpuflux/workloads.py` | Reproducible synthetic Poisson arrivals and burst profiles |
| Experiment runners | `src/gpuflux/runner.py` | Warm-replica and online threshold scale-up simulation |

## Named comparison policies

The experiment configuration currently defines three policies:

| Name | Initial GPUs | Target GPUs | Policy |
|---|---:|---:|---|
| `static_6gpu_baseline` | 6 | 6 | Fixed six-GPU replica placement |
| `static_9gpu_reference` | 9 | 9 | Fixed nine-GPU replica placement |
| `reactive_6_to_9gpu` | 6 | 9 | Add three GPUs after two consecutive ten-second windows each contain at least 63 arrivals |

The static nine-GPU reference is an always-provisioned comparison point. The
reactive policy is the existing threshold-based controller; it must not be
described as predictive. These specifications capture policy parameters and
placements. A common experiment orchestrator that instantiates all policies
on one shared request stream is a subsequent implementation step.

The specifications validate workload-model coverage, GPU ID bounds,
non-overlapping initial and additional GPU sets, and per-GPU model-memory fit.
The validation uses the configured model-memory assumptions; it does not
establish measured hardware feasibility.

## Request lifecycle

1. A request arrival event is processed by the event engine.
2. The request enters the FIFO queue for its model.
3. The scheduler examines model-queue heads and selects the oldest request
   with an eligible idle replica.
4. The selected GPU starts the request and a completion event is scheduled.
5. On completion, the GPU becomes idle, request metrics are recorded, and
   dispatch is attempted again.

A blocked head request for one model does not prevent a different model from
using an eligible idle GPU. FIFO order is preserved within each model queue.

## Dynamic scale-up lifecycle

1. Count observed arrivals in fixed windows.
2. Trigger after the configured number of consecutive windows meet the
   arrival threshold.
3. Mark additional GPUs as allocated and load the required model replicas.
4. Keep those replicas unavailable during the configured model-load delay.
5. Add the replicas to the scheduler when loading completes.

The current simulator assumes GPU provisioning is instantaneous. The configured
delay represents model loading/readiness, not cloud instance provisioning.
The detector uses observed arrivals and is reactive; it is not a demand
forecast.

## Modelling assumptions and limitations

- One active request per GPU; batching and concurrent streams are not modelled.
- GPU memory capacity and model footprints are experiment parameters, not
  measured hardware specifications.
- Service times are exponentially distributed around configured means.
- Synthetic requests are not individual requests reconstructed from the
  Alibaba cluster trace.
- KV-cache pool experiments and GPU replica orchestration experiments are
  separate evaluation tracks. They should not be combined into one claim
  without a defined interface and compatible units.
- Allocated GPU-seconds are simulated capacity-time, not measured energy,
  physical GPU consumption or cloud billing.
- A predictive scheduler remains future work until forecast outputs influence
  placement or scale-up decisions and are evaluated against the same baselines.

## Next architectural milestones

1. Add a trace/workload adapter with explicit provenance and time-resolution
   handling.
2. Add a demand-prediction interface that can be consumed by a scheduler.
3. Define a predictive scale-up policy with lead time and false-trigger costs.
4. Build a shared-stream experiment orchestrator for static, reactive and
   predictive policies, with fixed random seeds and machine-readable outputs.
5. Add SLO-aware scheduling and capacity constraints.
6. Only then consider a real inference-serving adapter and GPU validation.
