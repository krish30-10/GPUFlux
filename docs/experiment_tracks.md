# GPUFlux experiment tracks and evidence boundaries

GPUFlux contains multiple related research efforts. They share code and motivation, but their inputs, assumptions, and outputs are not interchangeable. Identify the track and evidence type whenever reporting a result.

## Track A — Alibaba MaaS 2026 aggregate telemetry

**Input:** Alibaba MaaS 2026 aggregate GPU telemetry and derived hourly profiles.

**What is observed:** GPU allocation and aggregate resource telemetry, including SM and GPU-memory utilisation where available.

**What is evaluated:** Forecasting and static/reactive/predictive policy replay over a chronological held-out interval. Policy-selected capacity and pressure outcomes are counterfactual estimates under an explicit scaling assumption.

**What this track supports:** Forecast-error comparisons on the stated temporal split and comparative aggregate capacity/pressure proxies under the documented replay assumptions.

**What it does not support:** Physical GPU removal or savings, request throughput, request latency, queue waiting time, energy, model placement feasibility, or request-level SLO claims. The trace records utilisation under the allocation that actually existed; it does not reveal the outcome of changing that allocation.

Canonical documentation:
- `docs/final_2026_research_report.md`
- `docs/final_2026_validation_protocol.md`
- `docs/consolidated_architecture.md`
- `docs/alibaba_research_evidence.md`

## Track B — Request-driven discrete-event simulator

**Input:** Explicitly synthetic request arrivals, service-time assumptions, model footprints, and simulator configuration.

**What is evaluated:** Request queues, model residency, replica placement, migration/loading delays, and simulated service metrics under controlled scenarios.

**What this track supports:** Testing simulator mechanics and comparing policies under the stated synthetic assumptions.

**What it does not support:** Claims that synthetic requests were observed in Alibaba telemetry or that simulated latency/throughput is production serving performance.

The historical result bundle is preserved in `handoff/`. Its README describes the provenance and limitations of those artifacts.

## Track C — Kaggle GenTD26 GPU-P95 predictive provisioning

This is a separate GPU-P95 workload reconstruction, forecasting, and replica-scheduling experiment. Selected components have now been refactored into the repository package `src/gpuflux/gentd26/` with synthetic-fixture tests.

**Implemented in this repository:**
- Eight-file input validation and 57-second workload reconstruction.
- Weighted EWMA/GPUFlux hybrid forecast construction.
- Past-only adaptive bias correction.
- V2 bounded-replica scheduling with provisioning delay and confirmed scale-down.
- Non-circular moving-block bootstrap and Holm step-down correction.
- CLI entry points in `experiments/gentd26/`.

**Current boundary:** This is a tested modular implementation of selected notebook components, not a complete migration or independent reproduction of every V1–V2.6 experiment. The original notebook has 785 cells; the GenTD26 section is cells 721–772. The source map records the stages, two stored cell errors, and the evidence limitations. V2.6.1 remains unavailable/not generated.

The raw Alibaba cluster-trace-v2026-GenAI CSV inputs and the complete output bundle are not included in Git. CI uses small synthetic fixtures; it does not download or execute the full external-data pipeline. Before claiming end-to-end reproducibility, run the reconstruction and experiment workflow against the pinned source dataset and verify all intermediate and final artifacts.

Canonical documentation:
- `docs/gentd26_notebook_recovery.md`
- `research/gentd26/README.md`

Do not combine GenTD26 GPU-P95 results with Track A or Track B metrics. The datasets, time bins, forecast definitions, and evaluation assumptions differ.

## Track D — Placement, migration, and uncertainty policies

This track contains reusable policy modules and research protocols for memory-aware placement, migration delay, deadline reservation, calibration, uncertainty handling, and policy robustness.

Each protocol should be interpreted using its own input assumptions, tests, and validation scope. The existence of a protocol or implementation does not imply that its experiment is part of the final Alibaba MaaS evaluation.

## Reporting rule

Every table, plot, abstract, and claim should identify its track, data source, evaluation window, and whether a quantity is observed, derived, synthetic, or counterfactual. A result from one track must not be used as validation for another track without a separately documented bridge and compatible units.
