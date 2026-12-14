# Milestone 35 — Risk-aware placement under migration and memory constraints

## Research question
Can a review-gated predictive placement policy retain some of the benefit of
forecast-driven placement while falling back to observed-demand placement when
a risk-review signal is absent?

## Policy definition
- **Reactive:** size the requested placement from current observed synthetic
  model demand.
- **Predictive:** size from the issuance-time next-step model-demand forecast.
- **Risk-aware:** use the forecast only on steps whose explicit boolean
  review flag is true; otherwise size from current observed demand.
- All policies use the same migration simulator, load-delay setting, GPU count,
  per-GPU memory budget, and workload realization.

A review flag authorizes forecast-informed sizing only. It is not a GPU-count
command, a memory-safety certificate, or an instruction to scale down.

## Evaluation
The experiment compares the policies on alternating synthetic chat/embed
bursts under perfect, 25% underforecast, and 25% overforecast scenarios.
Migration delays of zero, one, and two complete steps are evaluated. The
synthetic review trigger is declared before evaluation: the sum of issued
next-step model-demand forecasts must meet the configured review threshold
(default 4 demand units).

This trigger is a simulator control input, not the Milestone 34 Alibaba SM
pressure classifier. Alibaba aggregate GPU telemetry does not identify a
mapping from GPU-level SM pressure to per-model request demand or replica
placement. The current experiment therefore tests the policy interface and
its behavior under controlled synthetic inputs; it does not claim an end-to-end
telemetry-to-serving integration.

## Metrics
Total demand served and shortfall, served fraction, serving GPU-steps,
resident replica-steps, migration mode counts, placement activations, peak
transient GPU memory, service-gap steps, review steps, and reactive fallback
steps. Demand accounting and transient memory feasibility are checked by the
underlying simulator.

## Guardrails and limitations
- No placement may exceed the configured per-GPU memory budget.
- Existing make-before-break / break-before-make accounting is retained.
- No GPU-count reduction is inferred from Alibaba telemetry.
- No production throughput, latency, queueing, SLO, cost, or energy claim is
  made.
- The static policy is a clairvoyant reference and is not deployable.
- Synthetic demand units and review flags are not calibrated request-level
  measurements.

## Reproduction
```bash
python experiments/evaluate_risk_aware_placement.py --output-dir /kaggle/working
```

Outputs:
- `gpuflux_m35_risk_aware_placement_detail.csv`
- `gpuflux_m35_risk_aware_placement_summary.csv`

## Completion criteria
All tests pass; every policy run preserves demand accounting and the GPU memory
budget; output contains all forecast-error and migration-delay combinations;
and the report retains the separation between synthetic placement evidence and
aggregate telemetry pressure classification.
