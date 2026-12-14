# Predictive lead-time control

## Why this change is needed

The live Kaggle run measured approximately 46.6 seconds from a predictive
scale-up decision until the second vLLM replica was ready. The deployed
forecaster used a 30-second horizon and an EWMA-only arrival-rate estimate.
That configuration could recommend scale-up, but it did not establish that
the replica would be ready before the forecast target or before a workload
increase.

## Changes on this branch

- `DemandForecasterConfig.forecast_horizon_seconds` remains the target lead
  time and is configurable independently from the observation window.
- Optional `trend_weight` projects the recent arrival-rate slope across the
  forecast horizon. It defaults to zero to preserve the existing EWMA-only
  behavior and existing experiments.
- `ModelDemandForecaster.observe` accepts an actual observation duration.
  The gateway now passes elapsed time between demand collections, so a slow
  reconciliation/startup does not cause arrivals accumulated over a long
  interval to be mislabelled as a 15-second rate sample.
- `PredictiveControlScheduler` periodically invokes the control loop
  independently of request completion. It defaults to dry-run; actual
  process orchestration requires explicit `dry_run=False`.

## Recommended live configuration

For the observed 46.6-second cold-start:

- observation window: 15 seconds
- forecast horizon: 60 seconds
- EWMA alpha: 0.35
- trend weight: start at 0.25; evaluate 0.5 in a separate experiment
- scheduler interval: 15 seconds
- scheduler dry-run: true for initial inspection, then false for an approved
  controlled experiment

The 60-second horizon is a target timestamp, not a guarantee. The trend
projection is a lightweight linear extrapolation, not a learned forecast.
Record forecast issue time, target time, scale-up decision time, replica-ready
time, and burst-start time. Claim proactive scaling only when replica-ready
precedes the measured burst start.

## Operational cautions

- The scheduler uses a synchronous controller tick. A long reconciliation
  blocks the scheduler thread; actual elapsed observation duration is now
  measured correctly, but no new control decision is made during that
  reconciliation.
- The scheduler defaults to dry-run. Do not enable mutating mode without
  checking the target plan, GPU inventory, model ports, and endpoint health.
- A longer forecast horizon and positive trend weight can overpredict short
  spikes. Compare forecast error and unnecessary scale-ups over repeated
  trials before selecting production values.
- This runtime manages vLLM processes and logical GPU allocation on one host;
  it does not physically power GPUs on or off.
