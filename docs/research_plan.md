# GPUFlux — Initial Research Plan

This document records the planned investigation. It is a starting plan, not a claim that the methods or novelty have already been validated.

## Phase 1 — Understand the measurement study and dataset

- Read the base paper and extract its research questions, measurement methodology, findings, and limitations.
- Read the dataset download guide and inspect the actual schema.
- Start with small metadata/metrics files and one representative trace shard.
- Record timestamp coverage, sampling interval, missing values, units, and identifiers.
- Determine which fields can support workload modelling and which are unavailable.

**Deliverable:** paper notes, dataset schema notes, and a reproducible exploration notebook.

## Phase 2 — Define the workload model

- Identify model-level and application-level workload signals available in the trace.
- Separate directly observed trace fields from derived features.
- Specify how synthetic request arrivals, queue lengths, and service-time assumptions will be generated if the trace does not contain them.
- Define workload scenarios such as steady demand, bursts, shifts between models, and skewed popularity.

**Deliverable:** documented workload assumptions and scenario configurations.

## Phase 3 — Build the simulator and baselines

- Model a finite GPU resource pool and per-model resource requirements.
- Model request queues and service behaviour with explicit assumptions.
- Implement a static allocation baseline.
- Implement a reactive baseline that responds to current load or queue pressure.
- Validate simulator behaviour with small deterministic tests.

**Deliverable:** simulator, baseline policies, tests, and repeatable experiment runner.

## Phase 4 — Predictive scheduling

- Establish simple forecasting baselines first (for example, moving average or exponential smoothing).
- Evaluate forecast error and prediction horizon sensitivity.
- Use forecasts to inform placement or allocation decisions.
- Define how the policy handles forecast uncertainty, resource constraints, and latency targets.
- Avoid adding reinforcement learning unless simpler methods establish a clear need.

**Deliverable:** predictive policy and ablation experiments.

## Phase 5 — Comparative evaluation

Run each policy on the same workload scenarios, resource capacities, and random seeds.

Report:
- Throughput
- Median and P95 latency
- Queue waiting time
- Resource utilisation
- SLO violation rate
- Model transition/loading overhead
- Estimated cost, if assumptions can be defended

Include confidence intervals or repeated runs where appropriate. Report regressions and trade-offs, not only favourable cases.

**Deliverable:** experiment results, plots, and a reproducibility guide.

## Phase 6 — Limited serving validation

If suitable GPU hardware and time are available:
- Select a small model and a small number of workloads.
- Validate a limited subset of the simulator's assumptions.
- Record hardware, software versions, model configuration, and serving engine.
- Compare observed behaviour with simulation without generalising beyond the tested setup.

**Deliverable:** a bounded deployment-validation report.

## Research integrity checklist

- [ ] Trace observations and synthetic inputs are labelled separately.
- [ ] Dataset terms and attribution requirements are checked.
- [ ] Baselines are implemented before performance claims.
- [ ] Experiments use documented configurations and seeds.
- [ ] Results include trade-offs and negative findings.
- [ ] No numerical improvement is claimed before measurement.
