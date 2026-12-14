# Milestone 35.1 — Selective risk-gating sensitivity

## Research question
Does a review gate that selectively enables forecast-informed placement behave
differently from always-predictive and always-reactive placement as the review
threshold, forecast scenario, and migration delay vary?

## Gate definition
At step t, compute the normalized L1 disagreement between current observed
synthetic model demand and the issued next-step forecast:

`score_t = sum_m |forecast_{t+1|t,m} - demand_{t,m}| / max(sum_m demand_{t,m}, 1)`.

A review is active when `score_t >= threshold`. A reviewed step uses the
issued forecast for placement sizing; an unreviewed step uses current demand.
This score is available at decision time, but it is only a disagreement proxy.
It is not realized forecast error, a calibrated uncertainty estimate, or a
production risk classifier. In particular, a forecast can be wrong without
disagreeing with current demand, and a genuine future demand change can create
disagreement even when the forecast is accurate.

## Experimental design
- Alternating synthetic chat/embed bursts.
- Perfect, 25% underforecast, and 25% overforecast factors.
- Migration delays of 0, 1, and 2 complete steps.
- Reactive and predictive reference policies.
- Selective risk-aware policy at thresholds 0.1, 0.5, 1.0, and 2.0.
- Original Milestone 35 fixed aggregate-forecast threshold retained as a
  labeled comparator.

All policies share the same workload, placement simulator, GPU count, memory
budget, and migration-delay settings. No production request traces are used.

## Metrics
Served fraction, total shortfall, service-gap steps, serving GPU-steps,
resident replica-steps, migration modes, activations, peak transient memory,
review steps, fallback steps, and forecast-enabled fraction.

## Guardrails
- Demand accounting must balance.
- Peak transient memory must not exceed the configured per-GPU memory limit.
- The static clairvoyant reference is omitted from this policy sensitivity
  because it is not a deployable comparator.
- Aggregate Alibaba GPU telemetry is not mapped to model-specific request
  demand or placement actions.
- No production throughput, latency, SLO, cost, energy, or safe-scale-down claim.

## Reproduction
`python experiments/evaluate_selective_risk_aware_placement.py --output-dir /kaggle/working`

Outputs:
- `gpuflux_m35_1_selective_risk_detail.csv`
- `gpuflux_m35_1_selective_risk_summary.csv`

## Completion criteria
All tests pass; each scenario/delay/threshold combination is present; mixed
review and fallback activity is demonstrated for at least one nontrivial
configuration; demand accounting and memory limits hold; and interpretation
retains the distinction between ex-ante disagreement and realized forecast
error.
