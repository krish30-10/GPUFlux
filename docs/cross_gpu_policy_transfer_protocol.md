# Milestone 42 — Cross-GPU policy generalization

## Objective

Test whether a pressure-warning policy calibrated on other GPU types transfers
to a held-out GPU type. This is a leave-one-GPU-out (LOGO) policy-transfer
experiment on the prepared Alibaba MaaS aggregate telemetry.

## Design

For each of the three GPU types in turn:
- Hold one GPU type out from all policy calibration and threshold selection.
- Use the other GPU types' validation observations as source domains.
- Split each source GPU's validation observations chronologically into a
  calibration prefix and a threshold-selection suffix. The suffix must contain
  both pressure classes.
- Pool source-domain forecast residual ratios to estimate one shared
  multiplicative safety margin per forecast model.
- Pool source-domain adjusted forecast scores and labels to select one shared
  threshold per forecast model, minimizing false positives subject to the
  predeclared minimum recall (default 0.90).
- Apply the frozen margin and threshold to the held-out GPU's test period.
- Do not use the held-out GPU's validation labels for its transferred policy.

The underlying forecasting models remain per-GPU expanding-history forecasters.
Therefore this evaluates cross-GPU transfer of the calibration and decision
policy, not zero-shot transfer of the forecasting model itself.

## Comparators

1. Reactive issue-time SM threshold.
2. Raw predictive fixed threshold.
3. Source-calibrated predictive fixed threshold.
4. Source-calibrated, source-validation-tuned transferred threshold.

## Metrics

Per held-out GPU and forecast model: TP, FP, FN, TN, precision, recall,
false-positive rate, alert hours, alert transitions, source sample sizes,
pooled margin, transferred threshold, and source validation constraint status.

## Leakage controls

- Calibration and threshold selection use only source-GPU validation rows.
- Held-out GPU validation rows are not used to select its transferred policy.
- Held-out test labels are used only for final scoring.
- Embargo targets are excluded.
- Forecast issue timestamps must precede target timestamps.

## Evidence boundaries

This is aggregate telemetry policy evaluation. It does not demonstrate
counterfactual GPU removal, physical GPU savings, request throughput, queueing,
latency, tail latency, or SLO compliance. No GPU-count changes are issued.

## Reproduction

```bash
python -m pytest -q tests
python experiments/evaluate_cross_gpu_policy_transfer.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --output-dir /kaggle/working
```

Outputs:
- gpuflux_m42_cross_gpu_test_summary.csv
- gpuflux_m42_transfer_selection.csv
- gpuflux_m42_temporal_manifest.csv
- gpuflux_m42_forecasts.csv
