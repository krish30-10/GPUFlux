# GPUFlux — Final 2026 Alibaba MaaS Validation

## Stop condition

This is the final consolidated evaluation phase for the current research scope.
No additional policy features or numbered research milestones are planned unless
this benchmark exposes a correctness defect. Freeze the M42 code as the starting
point and record the exact commit used for the final run.

## Dataset

The primary real-data source is the Alibaba Cluster Trace 2026 MaaS/xMaaS dataset.
The prepared primary slice is seven days (days 140–146): 1,623,721 telemetry
rows, 1,663 instances, nine clusters, and five-minute source cadence.

Prepared inputs already used by the project:
- `gpuflux_weekly_telemetry.parquet`
- `daily_instance_mapping.parquet`
- official `app_metrics.csv`
- hourly aligned research input:
  `/kaggle/working/gpuflux_aligned_application_resource.csv`

The final policy replay uses the prepared 168-hour aligned table so that the
existing hourly forecaster and temporal validation contract remain unchanged.
The raw five-minute trace remains the provenance source and must not be replaced
by synthetic request records.

## Frozen comparison

For each GPU type, compare:
1. Static reference capacity.
2. Reactive policy using the previous completed telemetry observation.
3. Predictive policy using a one-hour-ahead forecast, selected and calibrated
   using validation observations only.

All policies share the exact held-out test timestamps. Forecast issuance must
precede the target observation. The reference GPU count is derived only from
the maximum observed allocation in train+validation, never from test data.
Default temporal split: train [0,96), embargo [96,97), validation [97,120),
embargo [120,121), test [121,168). The test window therefore contains 47 hours.

## Reported metrics

- Forecast MAE/RMSE and empirical prediction coverage.
- Counterfactual allocated GPU-hours proxy by policy.
- Capacity-time change versus static reference.
- Time above target utilisation and proxy physical capacity.
- Scale requests/completions and allocation stability.
- Observed allocated GPU-hours, reported separately for context.
- Memory guardrail exposure, reported but not used to infer a safe scale-down.

## Interpretation and limitations

The telemetry records observed utilisation under the allocations that actually
existed. It does not reveal counterfactual utilisation under a different GPU
count. Thus a lower replayed capacity proxy is not proof of physical GPU savings.
The dataset does not provide request-level arrival/completion timestamps,
queueing, per-request latency, throughput, or SLO outcomes. Those outcomes
cannot be claimed from the Alibaba trace.

The existing discrete-event simulator can report request latency, throughput,
queue wait and SLO violations only for explicitly synthetic request streams and
declared service-time assumptions. Such results must be presented as simulation,
not as Alibaba production outcomes. Physical GPU savings require a controlled
serving deployment or intervention with measured hardware and request-level
instrumentation.

## Reproduction in Kaggle

```python
%cd /kaggle/working/GPUFlux
!git fetch origin research/final-2026-validation:refs/remotes/origin/research/final-2026-validation
!git checkout -B research/final-2026-validation origin/research/final-2026-validation
!pip install -e .
!python -m pytest -q tests
!python experiments/evaluate_final_2026_validation.py \
  --aligned /kaggle/working/gpuflux_aligned_application_resource.csv \
  --output-dir /kaggle/working
!git rev-parse HEAD
!python experiments/audit_final_2026_outputs.py --input-dir /kaggle/working
```

## Final outputs

- `gpuflux_final_2026_policy_detail.csv`
- `gpuflux_final_2026_policy_summary.csv`
- `gpuflux_final_2026_forecast_summary.csv`
- `gpuflux_final_2026_margin_calibration.csv`
- `gpuflux_final_2026_temporal_manifest.csv`

The final report must include negative results, sensitivity, all policy
assumptions, the exact repository commit, and the limitations above.
