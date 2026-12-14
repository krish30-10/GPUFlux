# Milestone 40 — Causal real-trace policy-signal replay

## Objective

Move the real Alibaba MaaS telemetry track from a forecast/advisory join to a
strictly time-causal, held-out replay of decision signals. This milestone tests
whether one-hour-ahead calibrated SM-pressure forecasts add useful warning
information over a reactive signal based on the latest available observation.

It does **not** claim that GPUFlux has executed a production scheduler or
identified safe GPU removal.

## Source and partitions

Input is the prepared hourly aligned Alibaba MaaS telemetry CSV used by
Milestones 32–33. Required columns are:

- `gpu_type`, `time_s`
- `allocated_gpu`
- `mean_gpu_mem`, `mean_sm_util`
- `qps_norm`

The default 168-hour split uses train [0,96), validation [97,120), and test
[121,168), with embargo observations at the configured boundaries. The
forecast runner issues one-hour-ahead predictions from completed history.
Margins are calibrated on validation only. The test partition is used once
for final signal scoring.

## Decision-time contract

For a target hour t and forecast issue time t-1:

- Reactive signal: issue-time observed SM utilisation >= configured threshold.
- Predictive raw signal: raw one-hour-ahead forecast >= threshold.
- Predictive adjusted signal: validation-calibrated forecast with safety margin
  >= threshold.
- Memory guardrail: issue-time observed GPU-memory utilisation >= configured
  guardrail.
- Target-hour telemetry is joined only after decisions are fixed, for
  retrospective outcome scoring.

The target-hour memory value must never influence the decision at issue time.
No future values may be used to generate the forecast or decision.

## Matched comparisons and metrics

For each GPU type and forecast model, report held-out TP, FP, FN, TN,
precision, recall, false-positive rate, alert hours, alert transitions,
issue-time memory-guardrail hours, and target-time guardrail hours for context.
All signals share the same target hours and observed outcome labels.

## Evidence boundaries

The Alibaba trace is aggregate resource telemetry, not individual request
events. Therefore this milestone cannot measure request throughput, queue
waiting, request latency, tail latency, or SLO violations. Aggregate SM and
memory utilisation do not identify counterfactual performance under a changed
GPU allocation. The experiment issues no GPU-count changes and must keep
`safe_scale_down_identifiable=False`.

Outputs are replay-based evidence about pressure-warning signals, not a
production A/B test, measured GPU savings, or proof of end-to-end scheduling
improvement. The separate request-driven simulator remains synthetic and must
be reported separately.

## Reproduction

```bash
python -m pytest -q tests
python experiments/evaluate_causal_telemetry_replay.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --output-dir /kaggle/working
```

Outputs:
- `gpuflux_m40_temporal_manifest.csv`
- `gpuflux_m40_forecasts.csv`
- `gpuflux_m40_margin_calibration.csv`
- `gpuflux_m40_forecast_test_detail.csv`
- `gpuflux_m40_causal_replay.csv`
- `gpuflux_m40_policy_signal_summary.csv`

## Completion criteria

- Existing test suite and new M40 tests pass.
- Every forecast issue time matches an observed telemetry row.
- Decision features are sourced only from issue time.
- Validation-only calibration and held-out test scoring are enforced.
- No request-level or GPU-saving claims are made from aggregate telemetry.
- Results and negative findings are preserved as CSV artifacts.
