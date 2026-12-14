# GPUFlux Final Research Evaluation — Alibaba MaaS 2026

## Executive summary

GPUFlux's frozen final experiment was run on a prepared 168-hour, three-GPU-type slice of the Alibaba Cluster Trace 2026 MaaS telemetry. It compares static reference allocation, reactive allocation, and forecast-driven predictive allocation over the same 47-hour held-out test interval for each GPU type.

The replay reports a lower *counterfactual capacity-time proxy* for both adaptive policies than for the static reference. Predictive allocation uses more proxy capacity than reactive allocation but records fewer steps above the target-utilisation and physical-capacity proxies.

This is a trace-driven policy replay result. It is **not** evidence of physical GPU savings, production serving throughput, request latency, queueing, or SLO compliance. The final replay does not execute the separate multi-model placement/migration components against real inference requests.

## Dataset and evaluation design

- Source: Alibaba Cluster Trace 2026 MaaS/xMaaS.
- Research slice described in the project protocol: days 140–146; 1,623,721 telemetry rows; 1,663 instances; nine clusters; five-minute source cadence.
- Final policy input: prepared 168-hour aligned hourly table, with three GPU-type groups.
- Test interval: 47 hourly observations per GPU type.
- Split per GPU: train [0,96), embargo hour 96, validation [97,120), embargo hour 120, test [121,168).
- Forecast horizon: one hour ahead; forecasts are assigned an issue timestamp at the previous hourly observation.
- Forecast model: lowest validation MAE selected independently for each GPU type.
- Safety margin: calibrated on validation forecasts only, with 90% target coverage, then applied to test forecasts.
- Reference allocation: ceiling of the maximum observed allocated GPU count in train plus validation; test allocations are not used to set this reference.
- Policy parameters: target SM fraction 0.65; one-step scale-up delay; one-step scale-down delay; one-step cooldown.

The modelled issue-time schedule is derived from the hourly table. It is not a timestamp recorded from a deployed online forecasting service.

## Held-out policy results

The following values are copied from the final experiment console output. GPU-hour proxy totals are summed across the three GPU types.

| Policy | GPU-hours proxy | Change vs static reference | Steps above target proxy | Steps above physical-capacity proxy | Completed scaling events |
|---|---:|---:|---:|---:|---:|
| Static | 12,972 | 0.0% | 0 | 0 | 0 |
| Reactive | 2,941 | -77.33% | 84 | 30 | 44 |
| Predictive | 4,020 | -69.01% | 30 | 16 | 44 |

Arithmetic check:
- Static: 1,128 + 4,042 + 7,802 = 12,972 GPU-hours proxy.
- Reactive: 295 + 1,090 + 1,556 = 2,941 GPU-hours proxy.
- Predictive: 411 + 1,498 + 2,111 = 4,020 GPU-hours proxy.
- Reactive relative change: (2,941 / 12,972 - 1) × 100 = -77.33%.
- Predictive relative change: (4,020 / 12,972 - 1) × 100 = -69.01%.

Across the three GPU types, predictive replay used 1,079 more GPU-hours of proxy capacity than reactive replay (36.69% more relative to reactive), while recording 54 fewer above-target proxy steps and 14 fewer above-physical-capacity proxy steps. This is the central observed trade-off in this experiment: the predictive policy is less aggressive than reactive allocation and leaves more proxy capacity available.

The static row is a fixed reference allocation, not a measurement of a production static scheduler. Its zero above-capacity count is a consequence of holding the reference allocation fixed under this proxy definition; it should not be interpreted as a measured zero-risk guarantee.

## Forecast results

The validation-selected model was `seasonal_pred` for all three GPU types.

| GPU type | Raw MAE | Adjusted MAE | Raw RMSE | Adjusted RMSE | Test coverage after margin |
|---|---:|---:|---:|---:|---:|
| GPU 1 | 1.918 | 6.888 | 2.599 | 8.288 | 89.36% |
| GPU 2 | 2.007 | 7.009 | 2.702 | 8.355 | 89.36% |
| GPU 3 | 1.340 | 4.953 | 1.808 | 5.867 | 91.49% |

The adjusted predictions are conservative capacity signals, not unbiased point forecasts. Their larger MAE/RMSE reflects the added positive safety margin. The empirical test coverage is close to the 90% calibration target in this 47-hour test window, but this sample is too short to establish a general coverage guarantee.

## What is actually validated

Validated by this experiment:
- A chronological held-out replay over the prepared Alibaba 2026 hourly telemetry.
- Static, reactive, and predictive policies evaluated on the same timestamps.
- One-hour forecast issue-time checks in the replay.
- Forecast model selection and margin calibration on validation, with test metrics reported separately.
- A transparent capacity proxy derived from observed SM pressure and a reference GPU count.
- A quantitative trade-off between lower proxy capacity and proxy pressure violations.

Not validated:
- Physical GPU removal or actual GPU-hour savings.
- Counterfactual utilization under a changed GPU count.
- Model loading, multi-model placement, replica migration, or memory feasibility in this final trace replay.
- Request arrivals, queue depth, queue waiting time, request throughput, p50/p95/p99 latency, or SLO violations.
- Energy, power, cloud cost, or production operator overhead.
- A production online forecast issuance path.

The aggregate trace gives observed utilization under the allocations that were actually present. The replay assumes compute pressure scales linearly with the train/validation-derived reference GPU count and divides that pressure by the hypothetical allocation. This assumption is useful for a first-order capacity proxy, but it is not a measured counterfactual response curve. The policy's `above_target_proxy` and `above_physical_capacity_proxy` fields are therefore proxy indicators, not measured service failures.

## Interpretation

The strongest defensible conclusion is:

> On this selected 168-hour Alibaba MaaS 2026 telemetry slice, a one-hour-ahead forecast-driven capacity policy produced a more conservative counterfactual allocation than a reactive policy. Relative to the static reference, both adaptive policies reduced the replayed capacity-time proxy. Predictive allocation consumed more proxy capacity than reactive allocation but had fewer proxy pressure violations.

This is a promising trace-driven policy result, not yet proof that GPUFlux reduces real cluster GPU requirements while maintaining inference service quality.

## Architecture and scope at research closure

The final validated path is:

1. **Trace preparation** — externally prepared hourly per-GPU-type aggregates derived from the Alibaba 2026 trace and application metrics.
2. **Forecasting** — `forecast_runner.py` produces seasonal and expanding-history ridge forecasts with explicit target and issue timestamps.
3. **Forecast calibration** — `telemetry_margin.py` selects a validation-derived multiplicative safety margin and reports held-out accuracy/coverage.
4. **Capacity policy replay** — `policies.py` implements static, previous-observation reactive, and forecast-driven predictive policies.
5. **Evaluation** — `policy_evaluation.py` computes capacity-time and pressure proxies; `final_2026_validation.py` joins the frozen policy replay to the temporal manifest and observed telemetry.

The repository also contains separate experimental modules for multi-model placement, temporal placement, migration, reservations, and robustness. Those modules are not composed into the final Alibaba capacity-policy replay. GPUFlux should therefore be described as a research prototype with several tested subsystems and one trace-driven aggregate capacity-policy evaluation—not as a fully integrated production inference orchestrator.

## Final disposition

- Freeze feature development for this research cycle.
- Preserve the final validation branch and its five CSV outputs.
- Run the CSV audit script against the generated outputs and archive its result with the exact repository commit and input-file hashes.
- Update project-facing descriptions to distinguish demonstrated proxy results from unmeasured deployment outcomes.
- Prepare a paper/report using the conclusion and limitations above.
- Any future physical-savings claim requires a controlled deployment or counterfactual experiment with hardware telemetry and request-level instrumentation.

## Reproducibility artifacts

The Kaggle run generated:
- `gpuflux_final_2026_policy_detail.csv`
- `gpuflux_final_2026_policy_summary.csv`
- `gpuflux_final_2026_forecast_summary.csv`
- `gpuflux_final_2026_margin_calibration.csv`
- `gpuflux_final_2026_temporal_manifest.csv`

The console output was provided in the research conversation. The row-level CSV contents were not available to this documentation commit, so the arithmetic above is checked against the printed summary values; row-level audit is delegated to `experiments/audit_final_2026_outputs.py`. The Kaggle audit output subsequently confirmed the checked-out source commit as `dfdd8f4c8bb266a38cfafab44fadd5c33eea19c1` and reported `PASS`. Preserve this SHA with the five CSV outputs and audit log.
