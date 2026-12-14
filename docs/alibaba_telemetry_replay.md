# Alibaba MaaS telemetry replay: scope and methodology

## Purpose

GPUFlux now has a telemetry ingestion and chronological replay path for the
Alibaba 2026 MaaS GPU telemetry. This is separate from the existing
request-driven discrete-event simulator.

The first implementation is intentionally a data/replay foundation. It does
not yet claim that a new allocation policy improves production performance.

## What the source contains

The inspected weekly telemetry contains instance-level observations at
five-minute resolution, including timestamps, instance and cluster identifiers,
GPU allocation metadata, SM utilisation, GPU-memory utilisation, CPU usage,
and host-memory usage.

It does **not** contain individual inference request arrivals, request
completion times, queue lengths, per-request service times, or request SLO
outcomes. Therefore, telemetry replay cannot be used to report actual request
latency, throughput, queue waiting time, or SLO violations.

## Replay contract

`gpuflux.telemetry.build_telemetry_profile`:

- accepts the original instance-level telemetry DataFrame;
- optionally filters to a named GPU type;
- excludes rows without a valid positive GPU allocation or timestamp;
- rejects duplicates using the source key
  `(instance_id, time_s, cluster_id, gpu_count)` when cluster ID is present;
- aggregates observations by their original timestamp;
- preserves missing metric values and reports valid-observation counts;
- does not interpolate, forward-fill, resample, or invent timestamps.

`iter_telemetry_replay` yields those aggregated observations in chronological
order. `describe_telemetry_profile` reports the observed timestamp coverage
and cadence, including irregular intervals.

## What can be measured directly

The replay profile supports descriptive analysis of:

- observed allocated GPU count and active instance population;
- observed SM utilisation distribution (mean, median, P95);
- observed GPU-memory utilisation;
- observed CPU and host-memory usage;
- temporal changes and sampling cadence.

These are measurements from the source trace, not counterfactual policy
outcomes.

## What policy evaluation will require

A subsequent policy simulator may make hypothetical allocation decisions
while replaying the observed telemetry. Such results must be labelled
**replay-based counterfactual estimates**. They are not production A/B test
results.

In particular, SM utilisation is measured under the allocation that actually
existed. Removing GPUs could change throughput, queueing, memory pressure, and
SM utilisation. The trace does not reveal those counterfactual effects.
GPU-memory utilisation is also a separate constraint and must not be ignored
when deriving any SM-based capacity proxy.

Before comparing static, reactive, or predictive policies, the experiment
design must define:

1. the resource-demand signal available to each policy at decision time;
2. the capacity unit and feasible allocation bounds;
3. scaling-up and scaling-down delays and cooldowns;
4. how memory pressure constrains an allocation;
5. the objective and penalty for under-provisioning;
6. whether decisions use only past/current observations or future information;
7. which metrics are directly observed versus model-derived.

No policy should be credited with request-level latency or SLO improvements
without request-level source data or a separately validated serving model.

## Relationship to the request-driven simulator

The existing request simulator remains available for controlled experiments
with explicitly synthetic arrivals and service times. It is not the Alibaba
telemetry replay engine. Results from the two tracks must be reported
separately and their metrics must not be conflated.
