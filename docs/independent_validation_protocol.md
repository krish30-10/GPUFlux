# GPUFlux — prospective validation protocol (Milestone 18)

**Status:** protocol and input checks implemented; independent validation **not yet performed**.

## Study design

1. Obtain a new, non-overlapping period or independently collected MaaS workload. The existing days 140–146 are a single short observational sample; merely resplitting those same days does **not** constitute independent replication.
2. Define GPU-type groups, time boundaries, one-hour forecast horizon, missing-hour handling, and train/validation/test intervals **before** inspecting new test outcomes.
3. Partition all GPU types using the same hourly boundaries. Apply an explicit one-hour embargo at train→validation and validation→test transitions. The embargo is a conservative split convention, not a proof of feature leakage prevention.
4. Fit imputers, scalers, QPS bin thresholds, model coefficients, hyperparameters, and adaptive-selector rules on training data, using validation data for selection. Freeze them before final test scoring. Any rolling forecast refits must use only observations available at each forecast's recorded issuance time.
5. Save for each prediction: GPU type, target timestamp, **actual** issue timestamp from the forecast runner, training cutoff timestamp, model version/configuration, horizon, predicted SM percentage, and subsequently observed SM percentage. Do not fabricate issue timestamps from the target time.
6. Evaluate seasonal, univariate Ridge, and application-aware Ridge on identical test targets. Report per-type MAE, RMSE, paired differences, block-bootstrap sensitivity (6, 12, 24, 36, 48 hours where sample length permits), and the number of evaluated hours. Report exploratory subgroup analyses as such.
7. Run static, reactive, and predictive counterfactual policies with prespecified reference allocations, floors, delays, cooldown and SM targets. Report GPU-hours as **capacity-time proxies**, not actual savings. Memory safety, latency, and SLO claims require per-device placement and request-level measurements.

## Tools

The `gpuflux.temporal_validation` module enforces common hourly grids, exclusive boundaries, duplicate rejection and explicit forecast issue-time ordering. It does **not** train models or independently verify that feature engineering used only historical data.

Example manifest on the **existing** 168-hour sample, useful solely for a protocol smoke test:

```bash
python experiments/create_temporal_split_manifest.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --train-end 96 --validation-end 120 --test-end 168 --gap-hours 1 \
  --output /kaggle/working/gpuflux_temporal_split_manifest.csv
```

This produces 96 train, 23 validation, 47 test and 2 embargo hours per GPU type. **Do not use this example to claim a new independent test**: the existing Step16 predictions were already developed and examined on overlapping data. The previous results remain the historical exploratory benchmark.

## Acceptance criteria for a new study

- Dataset provenance and non-overlap established; new evaluation period declared before test inspection.
- Forecast issue times and feature availability verified from the runner.
- Preprocessing and model selection performed without final-test labels.
- Equal target sets and complete error reporting for all model baselines.
- Bootstrap uncertainty and block-length sensitivity reported without cherry-picking.
- Proxy policy results distinguished from operational feasibility and serving measurements.
