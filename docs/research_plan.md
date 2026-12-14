# GPUFlux — Research Plan

This plan separates directly observed Alibaba MaaS telemetry experiments from
request-level simulation. It is a research plan, not a claim that the proposed
policies have already improved production performance.

## Research question

Can workload-aware GPU orchestration make more efficient allocation decisions
under changing resource conditions, compared with static and reactive
baselines?

The Alibaba 2026 MaaS trace is the primary real-world measurement input. Its
available fields are resource telemetry, not individual inference requests.
The project will not present telemetry-derived synthetic arrivals as original
Alibaba request data.

## Phase 1 — Dataset and measurement audit

- Read the base paper and dataset documentation.
- Verify schema, source keys, timestamps, sampling cadence, units, missingness,
  GPU allocation semantics, and dataset terms.
- Preserve original observations and distinguish raw fields from derived
  aggregates.
- Validate the dominant GPU type selection and temporal representativeness.

**Deliverable:** reproducible Kaggle data audit and documented schema.

## Phase 2 — Real telemetry ingestion and replay

- Load the original Alibaba MaaS telemetry in Kaggle.
- Build chronological five-minute profiles without interpolation or invented
  observations.
- Preserve active GPU population, allocation counts, SM utilisation,
  GPU-memory utilisation, CPU usage, and host-memory usage.
- Validate replay order, cadence, missing values, and coverage.
- Export derived profile data and diagnostics, not the large raw dataset, to
  GitHub.

**Deliverable:** tested telemetry replay module and reproducible notebook.

## Phase 3 — Define a defensible telemetry control problem

Before policy comparisons, specify:

- the resource-pressure signal observable at each decision time;
- how SM and GPU-memory pressure jointly constrain capacity;
- allocation units and feasible minimum/maximum capacity;
- scale-up/down delays, cooldowns, and decision intervals;
- the cost of excess capacity versus under-provisioning;
- how policies are prevented from using future observations;
- which outputs are observed facts and which are counterfactual estimates.

The Alibaba trace records utilisation under the allocation that actually
existed. It does not identify what would have happened under a different
allocation. Any policy evaluation using replay is therefore a
replay-based counterfactual simulation with explicit assumptions and
sensitivity analysis.

**Deliverable:** formal policy/evaluation specification reviewed before
implementation.

## Phase 4 — Telemetry-driven policy baselines

- Establish a static allocation baseline.
- Implement a reactive policy using only currently available telemetry.
- Implement a predictive policy using past observations and a defined forecast
  horizon.
- Ensure identical trace windows and information constraints across policies.
- Add unit tests for decisions, capacity bounds, cooldowns, and no-future-data
  leakage.

**Deliverable:** static, reactive, and predictive telemetry policies.

## Phase 5 — Comparative evaluation

Report telemetry-supported measures such as:
- allocated GPU capacity over time and GPU-capacity-time;
- observed versus policy-selected capacity;
- SM and memory pressure exposure;
- time spent above declared pressure thresholds;
- scale-up/down events and response delay;
- over-allocation and under-provisioning proxies;
- sensitivity to thresholds, target utilisation, delays, and forecast horizon.

Do not report actual request latency, throughput, queue waiting time, or
request-level SLO violations from this dataset. Those fields are unavailable.

**Deliverable:** reproducible experiments, plots, uncertainty/sensitivity
analysis, and limitations.

## Separate request-driven simulator track

The existing discrete-event simulator remains useful for controlled
request-level experiments with explicitly synthetic arrivals and service-time
assumptions. Those results can help validate scheduler mechanics and explore
latency trade-offs, but they must be reported separately from Alibaba
telemetry replay and must not be described as Alibaba production outcomes.

## Phase 6 — Limited serving validation (optional)

If suitable GPU hardware and request-level instrumentation are available,
validate a bounded subset of the orchestration assumptions using a real
inference deployment. Record hardware, software versions, model configuration,
and serving engine. Do not generalise beyond the tested setup.

## Research integrity checklist

- [ ] Original trace observations are preserved and provenance is recorded.
- [ ] Trace-derived features are distinguishable from raw source fields.
- [ ] No request-level data is fabricated or implied.
- [ ] Policies use only information available at their decision time.
- [ ] Counterfactual assumptions and sensitivity analyses are explicit.
- [ ] Static and reactive baselines are established before predictive claims.
- [ ] Results include negative findings and trade-offs.
- [ ] No numerical improvement is claimed before measurement.
