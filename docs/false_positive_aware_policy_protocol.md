# Milestone 41 — False-positive-aware predictive policy optimization

## Objective

Determine whether validation-only threshold selection can reduce false-positive
GPU-pressure alerts while preserving a predeclared minimum recall. This is a
policy-signal experiment on the prepared Alibaba MaaS aggregate telemetry, not
a live GPU allocator or production A/B test.

## Chronological design

Use the same default chronological manifest as M40:
- Train: [0, 96)
- Embargo: [96, 97)
- Validation: [97, 120)
- Embargo: [120, 121)
- Test: [121, 168)

The 23 validation targets are split chronologically:
- First 11 rows: estimate per-GPU/model multiplicative forecast safety margin.
- Remaining 12 rows: select per-GPU/model decision threshold.
- Final 47 test rows: held-out evaluation only.

The calibration and threshold-selection subsets are disjoint. No test labels,
features, or outcomes may affect the margin or threshold.

## Policies

For each GPU type and forecast model:
1. Reactive fixed threshold: issue-time observed SM >= 15%.
2. Raw predictive fixed threshold: raw forecast >= 15%.
3. Margin-adjusted fixed threshold: validation-calibrated forecast >= 15%.
4. Margin-adjusted validation-tuned threshold: adjusted forecast >= selected threshold.

The threshold selector minimizes false positives subject to a predeclared
minimum validation recall (default 0.90). If the recall constraint is infeasible,
the fallback maximizes recall, then minimizes false positives and alert volume;
the infeasibility is explicitly recorded.

## Metrics

Held-out TP, FP, FN, TN, precision, recall, false-positive rate, alert hours,
and alert transitions. Report selected threshold, validation confusion matrix,
calibration sample size, threshold-selection sample size, and whether the
validation recall constraint was met.

## Evidence boundaries

This experiment only evaluates pressure-warning signals. Aggregate telemetry
does not identify counterfactual GPU removal, physical GPU savings, request
throughput, queueing, latency, tail latency, or SLO compliance. No GPU-count
changes are issued. The synthetic scheduling simulator remains separate.

## Reproduction

```bash
python -m pytest -q tests
python experiments/evaluate_false_positive_aware_policy.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --output-dir /kaggle/working
```

Outputs:
- gpuflux_m41_policy_test_summary.csv
- gpuflux_m41_validation_threshold_selection.csv
- gpuflux_m41_test_observations.csv
- gpuflux_m41_temporal_manifest.csv
- gpuflux_m41_forecasts.csv
