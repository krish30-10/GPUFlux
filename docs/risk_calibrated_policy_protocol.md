# Milestone 34 — Risk-calibrated telemetry policy selection

## Research question
Can a per-GPU, per-forecast-model pressure-review policy jointly select a
forecast safety margin and SM-utilisation threshold using validation data,
while meeting a predeclared recall target and limiting false alarms?

## Predeclared protocol
- Forecasts: the same one-hour-ahead seasonal, univariate Ridge, and
  application-aware Ridge predictions used by Milestone 33.
- Temporal split: 96 training hours, 23 validation hours, 47 test hours, and
  the existing one-hour embargo convention per GPU type.
- Candidate multiplicative margins: 0%, 10%, 20%, 30%, 50%, 75%, and 100%.
- Candidate SM thresholds: 10, 12.5, 15, 17.5, 20, 22.5, and 25 percentage
  points.
- Selection constraints: validation recall >= 0.90 and validation
  false-positive rate <= 0.15. These are policy-design targets, not measured
  service SLOs.
- For feasible candidates, maximize validation precision, then minimize
  false-positive rate, then prefer the smaller margin and higher threshold.
- If no candidate is feasible, select the best validation recall/false-alarm
  compromise and explicitly mark it infeasible. Do not silently relax limits.
- Freeze the selected GPU/model-specific margin and threshold. Evaluate once
  on the later test partition against raw fixed-threshold and legacy
  validation-margin baselines.

## Leakage and audit controls
Selection accepts forecast rows plus the temporal manifest, validates issue
timestamps and rejects embargo targets. It reads only validation labels when
choosing parameters. The test evaluator applies frozen selections and reports
test confusion matrices; test outcomes do not feed back into selection.
The test-label mutation unit test verifies that changing test actuals leaves
the selected policy unchanged.

## Metrics
Per-GPU/model validation feasibility, selected margin and threshold, TP, FP,
FN, TN, precision, recall, and false-positive rate. Test reports the same
classification metrics for raw, legacy-margin, and risk-calibrated policies.
The outputs preserve per-target detail for auditability.

## Interpretation limits
The classification target is observed SM utilisation crossing a chosen
threshold. It is a compute-pressure review signal, not request arrivals,
queueing delay, token throughput, latency, or an SLO. Thresholds and margins
are selected on a short validation partition (23 hourly observations per GPU);
results may be unstable and must be interpreted with that sample-size limit.
A validation-feasible policy is not guaranteed to remain feasible on test.

The Alibaba aggregate trace does not identify a causal response to GPU
removal. The policy emits review flags only: it does not change GPU counts,
claim memory-safe scale-down, or establish cost/energy savings. A separate
request-level serving trace and controlled placement interventions are needed
to connect these signals to the multi-model LLM serving simulator.

## Reproduction
```bash
python experiments/evaluate_risk_policy.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --output-dir /kaggle/working
```

Outputs:
- `gpuflux_m34_temporal_manifest.csv`
- `gpuflux_m34_forecasts.csv`
- `gpuflux_m34_legacy_margin_baseline.csv`
- `gpuflux_m34_validation_selection.csv`
- `gpuflux_m34_test_policy_detail.csv`
- `gpuflux_m34_test_policy_summary.csv`

The main contribution is a leakage-controlled, constrained decision-policy
selection and audit layer, not a claim of production scheduler performance.
