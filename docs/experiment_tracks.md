# GPUFlux experiment tracks and evidence boundaries

GPUFlux contains multiple related research efforts. They share code and motivation, but their inputs, assumptions, and outputs are not interchangeable.

## Track A — Alibaba MaaS 2026 aggregate telemetry (primary real-world measurement track)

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

## Track B — Request-driven discrete-event simulator (synthetic workload track)

**Input:** Explicitly synthetic request arrivals, service-time assumptions, model footprints, and simulator configuration.

**What is evaluated:** Request queues, model residency, replica placement, migration/loading delays, and simulated service metrics under controlled scenarios.

**What this track supports:** Testing simulator mechanics and comparing policies under the stated synthetic assumptions.

**What it does not support:** Claims that synthetic requests were observed in Alibaba telemetry or that simulated latency/throughput is production serving performance.

The historical result bundle is preserved in `handoff/`. Its README describes the provenance and limitations of those artifacts.

## Track C — Kaggle GenTD26 GPU-P95 scheduling experiments (separate, not yet source-controlled here)

A separate Kaggle working-directory experiment discussed during project development used 284 prediction observations, hybrid GPU-P95 forecasts, rolling positive-residual quantiles, and simulated replica scheduling. Its exploratory versions included baseline, uncertainty-adjusted, chronological holdout, and bootstrap sensitivity runs.

**Repository status:** The executable notebook/source scripts, exact input-data provenance, and complete generated result bundle for this track are not present in this repository tree at the time this guide was written. The console logs alone are not sufficient for independent reproduction.

**Required before integration or publication:**
1. Add the original notebook or refactored source scripts.
2. Record the dataset source, extraction procedure, schema, units, timestamps, and licence/terms.
3. Preserve the exact forecast and scheduler implementation, including the final corrected bootstrap inference if used.
4. Add immutable configuration and environment/version manifests.
5. Add the per-observation forecast and scheduling traces plus summary CSVs, or a documented artifact location with checksums.
6. Add an audit script and tests that validate chronology, matched configurations, no-look-ahead residual estimation, and metric arithmetic.

Do not combine Track C metrics with Alibaba MaaS telemetry results. They are separate datasets and evaluation setups.

## Reporting rule

Every table, plot, abstract, and claim should identify its track, data source, evaluation window, and whether a quantity is observed, derived, synthetic, or counterfactual. A result from one track must not be used as validation for another track without a separately documented bridge and compatible units.
