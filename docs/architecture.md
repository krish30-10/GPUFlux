# GPUFlux Architecture

## Current prototype boundary

The first reusable implementation is a discrete-event request simulator. It is
not a production inference server, and the current online scale-up controller
is reactive threshold-based. The forecasting work in the research notebook is
not yet connected to the GPU replica scale-up decision.

A separate Alibaba MaaS telemetry path is being added. It replays observed
resource telemetry and must not be confused with request replay.

## Component flow

```mermaid
flowchart TD
    A[Request workload] --> B[Request generator]
    B --> C[Discrete-event engine]
    C --> D[Per-model FIFO queues]
    D --> E[Scheduling policy]
    E --> F[GPU cluster and model replicas]
    F --> G[Request completion events]
    G --> H[Request metrics]

    T[Alibaba MaaS telemetry] --> P[Telemetry profile builder]
    P --> R[Chronological telemetry replay]
    R --> S[Telemetry policy evaluation]
    S --> M[Resource allocation metrics]

    H --> V[Separate evaluation reports]
    M --> V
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
| Synthetic workload generation | `src/gpuflux/workloads.py` | Reproducible synthetic Poisson arrivals and burst profiles |
| Request experiment runners | `src/gpuflux/runner.py` | Warm-replica, threshold scale-up and matched-stream comparisons |
| Alibaba telemetry ingestion/replay | `src/gpuflux/telemetry.py` | Aggregation and chronological replay of observed GPU telemetry |

## Request-driven simulator

The existing request simulator remains a controlled experimental track. It
accepts explicitly synthetic request arrivals and service-time assumptions.

The experiment configuration currently defines three request-simulation
policies:

| Name | Initial GPUs | Target GPUs | Policy |
|---|---:|---:|---|
| `static_6gpu_baseline` | 6 | 6 | Fixed six-GPU replica placement |
| `static_9gpu_reference` | 9 | 9 | Fixed nine-GPU replica placement |
| `reactive_6_to_9gpu` | 6 | 9 | Add three GPUs after two consecutive ten-second windows each contain at least 63 arrivals |

The reactive request policy is threshold-based; it must not be described as
predictive. The shared-stream runner clones the same immutable request stream
for each policy and returns a SHA-256 digest to verify workload identity.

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

## Alibaba telemetry replay

The telemetry path consumes the original instance-level Alibaba MaaS
observations. `build_telemetry_profile` validates the source key, excludes
records without a known positive GPU allocation, aggregates metrics at the
original timestamps, and preserves missing values. It does not interpolate,
resample, forward-fill, or generate request arrivals. `iter_telemetry_replay`
yields observations chronologically.

This path supports descriptive analysis of observed GPU allocations, active
instances, SM utilisation, GPU-memory utilisation, CPU usage, and host-memory
usage. It is a replay of measured telemetry, not a replay of individual
inference requests.

A later policy evaluator may make hypothetical allocation decisions while
replaying these observations. Such outcomes must be labelled replay-based
counterfactual estimates. The source utilisation was measured under the
allocation that actually existed; changing that allocation could change
throughput, queueing, memory pressure, and utilisation. The trace alone does
not reveal those effects.

SM utilisation must not be treated as a complete demand signal without
considering GPU-memory pressure. The source does not provide request latency,
request queue lengths, per-request service times, or request-level SLO outcomes.
Consequently, telemetry replay cannot establish actual request latency or SLO
improvements.

The detailed replay contract and evaluation limitations are documented in
`docs/alibaba_telemetry_replay.md`.

## Dynamic scale-up lifecycle in the request simulator

1. Count observed arrivals in fixed windows.
2. Trigger after the configured number of consecutive windows meet the
   arrival threshold.
3. Mark additional GPUs as allocated and load the required model replicas.
4. Keep those replicas unavailable during the configured model-load delay.
5. Add the replicas to the scheduler when loading completes.

The current simulator assumes GPU provisioning is instantaneous. The
configured delay represents model loading/readiness, not cloud instance
provisioning. The detector uses observed arrivals and is reactive; it is not a
demand forecast.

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
- Allocated GPU-seconds in the request simulator are simulated capacity-time,
  not measured energy, physical GPU consumption or cloud billing.
- A predictive scheduler remains future work until forecast outputs influence
  placement or scale-up decisions and are evaluated against the same baselines.

## Next architectural milestones

1. Validate telemetry ingestion and replay against the full Alibaba source
   data in the Kaggle notebook.
2. Define an auditable resource-pressure signal using both SM and memory
   telemetry, without treating it as request-level demand.
3. Specify capacity bounds, scaling delays, cooldowns, and explicit
   under-provisioning penalties.
4. Implement static and reactive telemetry policies, then add predictive
   decisions using past-only observations.
5. Evaluate replay-based counterfactuals with sensitivity analyses and clear
   separation of observed versus model-derived metrics.
6. Keep request-level serving validation as a separate future step requiring
   request-level data or a separately validated serving model.

## Matched-stream request evaluation

The function `run_policy_comparison` accepts one generated request stream and
runs every selected experiment against clones of that stream. Each run has
independent mutable request state, event engine, and GPU cluster. The result
includes a SHA-256 fingerprint of immutable request fields, allowing the
experiment record to verify that every policy saw identical workload input.
