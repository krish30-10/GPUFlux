# GPUFlux: Forecast-Driven GPU Capacity Policy Replay on Alibaba MaaS 2026 Telemetry

**Research paper draft — December 2026**  
**Project:** GPUFlux  
**Evaluation branch:** `research/final-2026-validation`  
**Reproduction commit reported by the Kaggle run:** `dfdd8f4c8bb266a38cfafab44fadd5c33eea19c1`

## Abstract

Dynamic inference workloads create a resource-allocation problem: fixed capacity can leave resources underused, while reactive scaling may respond only after utilization changes. GPUFlux is a research prototype investigating forecast-informed GPU capacity decisions for multi-model inference systems. This paper reports a trace-driven evaluation of three capacity policies—static reference, reactive, and one-hour-ahead predictive—using a prepared 168-hour slice of Alibaba Cluster Trace 2026 MaaS telemetry, grouped into three GPU types. The experiment uses chronological train, validation, embargo, and held-out test partitions; selects forecast models on validation data; and calibrates a multiplicative safety margin using validation-only residuals.

Across the three GPU groups and 47 held-out hourly observations per group, the static reference, reactive, and predictive policies accumulated 12,972, 2,941, and 4,020 counterfactual GPU-hours, respectively. Relative to the static reference, the reactive and predictive policies reduced this capacity-time proxy by 77.33% and 69.01%. Predictive replay used 36.69% more proxy capacity than reactive replay, but recorded 54 fewer steps above the target-utilization proxy and 14 fewer steps above the proxy physical-capacity threshold. These results expose a capacity-versus-pressure trade-off in this replay. They do not demonstrate physical GPU savings, inference throughput, request latency, queueing, or service-level objective compliance. We describe the validated path, assumptions, evidence boundaries, and experiments needed before deployment claims can be made.

**Keywords:** GPU scheduling; inference serving; resource allocation; workload forecasting; Alibaba MaaS; trace-driven evaluation; capacity planning.

## 1. Introduction

Large-scale inference services must allocate accelerator capacity across changing workloads and heterogeneous models. Demand variation can make fixed allocations inefficient, while reactive policies operate on observations that may lag the workload state. Forecast-informed allocation is a potential way to anticipate changes and trade some capacity efficiency for lower utilization pressure.

GPUFlux explores this problem as a research prototype. Its broader repository contains experimental components for forecasting, resource-aware placement, temporal placement, migration, reservations, and robustness. The final Alibaba MaaS 2026 experiment reported here has a narrower scope: it evaluates aggregate GPU capacity policies from hourly telemetry. It does not jointly execute the repository's multi-model placement and migration components against live inference requests.

The research question addressed by this evaluation is:

> On a selected Alibaba MaaS 2026 telemetry slice, how do static, reactive, and forecast-driven capacity policies compare in counterfactual capacity-time and utilization-pressure proxies?

The contribution is an auditable chronological replay that compares three policies on common held-out timestamps, separates validation-time model and margin selection from test scoring, records forecast issue and target times, and reports the proxy trade-off without interpreting it as measured serving performance.

## 2. Dataset and preparation

The project protocol identifies Alibaba Cluster Trace 2026 MaaS/xMaaS as the primary real-data source. The selected seven-day source slice covers days 140–146 and is described in the project materials as containing 1,623,721 telemetry rows, 1,663 instances, nine clusters, and a five-minute source cadence.

The final policy experiment does not replay those raw five-minute records directly. It consumes an externally prepared, aligned 168-hour table with three GPU-type groups. The raw trace is the provenance source; the hourly aligned table is the direct input to the final forecaster and policy replay. This distinction matters because the final result is conditional on the preparation and aggregation that produced the hourly input.

The final held-out interval contains 47 hourly observations for each GPU type. The three groups are anonymized in the exported audit output by stable identifiers rather than human-readable GPU model names. We therefore refer to them as GPU 1, GPU 2, and GPU 3.

## 3. Experimental design

### 3.1 Chronological partitioning

Each GPU group uses the same 168-hour temporal protocol:

| Partition | Hour indices | Number of observations |
|---|---:|---:|
| Train | [0, 96) | 96 |
| Embargo | [96, 97) | 1 |
| Validation | [97, 120) | 23 |
| Embargo | [120, 121) | 1 |
| Test | [121, 168) | 47 |

The embargo observations separate the training, validation, and test intervals. All GPU groups are required to share the same hourly timestamps and cadence. Forecast targets must have explicit issue timestamps strictly earlier than their target timestamps. Test observations are not used to choose the forecast model, calibrate the safety margin, or set the reference GPU count.

### 3.2 Forecasting and calibration

The forecasting implementation produces one-hour-ahead predictions. It includes a seasonal persistence prediction and expanding-history ridge variants, including a base utilization model and an application-aware model using normalized QPS. For target hour (t), the modelled issue time is the timestamp of the preceding completed hourly observation. The expanding-history fits use labels strictly earlier than the target.

Forecast model selection is performed independently for each GPU group using validation MAE. The selected model for all three groups was `seasonal_pred`. A multiplicative safety margin is then calibrated from validation residual ratios to target 90% empirical coverage, subject to the configured prediction floor and minimum calibration sample count. The calibrated margin is applied to test predictions.

The adjusted forecast is intentionally a conservative capacity signal rather than an unbiased point estimate. Accordingly, its MAE and RMSE can be higher than those of the raw forecast after the positive margin is applied. Test coverage is descriptive for this finite test window and does not establish a general statistical coverage guarantee.

### 3.3 Capacity policies

The experiment compares:

1. **Static reference:** a fixed reference allocation derived from the ceiling of the maximum observed allocated GPU count in the train-plus-validation period.
2. **Reactive:** an allocation policy driven by the previous completed telemetry observation.
3. **Predictive:** an allocation policy driven by the one-hour-ahead adjusted forecast.

The test allocation is not used to define the static reference. The configured target SM fraction is 0.65. The replay uses a one-step scale-up delay, a one-step scale-down delay, and a one-step cooldown. The same test timestamps are used for all three policies.

### 3.4 Capacity and pressure proxies

The final evaluation computes a counterfactual capacity-time proxy and pressure indicators. The underlying trace reports utilization under the allocations that actually existed. It does not reveal what utilization would have been after changing the GPU count.

The replay therefore makes a simplifying assumption: compute pressure scales linearly with the train/validation-derived reference GPU count. It holds that pressure proxy fixed and divides it by each hypothetical policy allocation. The resulting proxy utilization is compared with the configured target and a proxy physical-capacity threshold.

These values are modelled indicators under the replay assumption. They are not measurements of actual utilization after scaling, physical GPU consumption, request failures, or service-level violations. The static policy's zero above-capacity count follows from the fixed reference allocation and this proxy definition; it is not a zero-risk guarantee.

## 4. Results

### 4.1 Held-out policy comparison

The final experiment console output, independently checked for row-level consistency by the submitted audit script, reports the following totals across the three GPU groups:

| Policy | GPU-hours proxy | Change vs static | Steps above target proxy | Steps above physical-capacity proxy | Completed scaling events |
|---|---:|---:|---:|---:|---:|
| Static | 12,972 | 0.00% | 0 | 0 | 0 |
| Reactive | 2,941 | -77.33% | 84 | 30 | 44 |
| Predictive | 4,020 | -69.01% | 30 | 16 | 44 |

The audit's unrounded capacity-time changes are -77.3281% for reactive and -69.0102% for predictive. The reported rounded values are therefore -77.33% and -69.01%.

Predictive replay used 1,079 more GPU-hours of proxy capacity than reactive replay, or 36.69% more relative to reactive. In exchange, it recorded 54 fewer steps above the target-utilization proxy and 14 fewer steps above the proxy physical-capacity threshold. Both adaptive policies used less proxy capacity-time than the static reference.

The central result is therefore not that predictive allocation dominates reactive allocation on every metric. Rather, the predictive policy is more conservative in this replay: it uses more proxy capacity than the reactive policy while recording fewer proxy pressure exceedances.

### 4.2 Forecast results

The selected model was `seasonal_pred` for each GPU group.

| GPU group | Raw MAE | Adjusted MAE | Raw RMSE | Adjusted RMSE | Test coverage after margin |
|---|---:|---:|---:|---:|---:|
| GPU 1 | 1.918 | 6.888 | 2.599 | 8.288 | 89.36% |
| GPU 2 | 2.007 | 7.009 | 2.702 | 8.355 | 89.36% |
| GPU 3 | 1.340 | 4.953 | 1.808 | 5.867 | 91.49% |

The empirical coverage values are close to the 90% validation calibration target in this 47-observation test interval. The adjusted errors are larger because the safety margin increases predictions to reduce underforecast risk. With only 47 test observations per group and one selected trace slice, these coverage results should be treated as descriptive rather than as a guarantee under distribution shift.

### 4.3 Reproducibility audit

After updating the Kaggle checkout to the final validation branch, the output audit completed with status **PASS** at commit `dfdd8f4c8bb266a38cfafab44fadd5c33eea19c1`.

The audit verified:
- 423 policy-detail rows (three policies × 47 test observations × three GPU groups);
- 9 policy-summary rows;
- 9 forecast-summary rows;
- 9 calibration rows;
- 504 temporal-manifest rows (168 hours × three GPU groups);
- consistent timestamps across the three policies;
- expected partition counts and chronological ordering;
- agreement between row-level allocations and summary GPU-hour proxies;
- consistency of reported percentage changes against static reference totals; and
- one selected forecast model per GPU group, with expected test and calibration sample counts.

The audit validates structural and arithmetic consistency of the exported CSVs. It does not validate the linear pressure assumption, the external data-preparation pipeline, or the real-world accuracy of counterfactual allocations.

## 5. Discussion

The replay indicates that both adaptive policies can reduce the capacity-time proxy relative to a static reference under the chosen assumptions. The reactive policy minimizes the reported proxy capacity-time total, but it also has more target and proxy-capacity exceedances than the predictive policy. The predictive policy occupies an intermediate point: it uses more proxy capacity than reactive allocation and has fewer pressure exceedances.

This pattern is consistent with a capacity-versus-pressure trade-off, not proof of a universally optimal policy. The appropriate operating point would depend on the actual cost of reserved GPU capacity, the consequences of saturation, workload burstiness, scaling delay, model-loading overhead, and service-level objectives. Those quantities are not measured in this final trace replay.

The forecast results also require careful interpretation. The seasonal persistence model was selected by validation MAE for all three groups. The positive margin changes the forecast objective from point accuracy toward conservative capacity estimation. The resulting test coverage is close to the target in this sample, but it is not evidence that coverage will remain calibrated across other time periods, clusters, workload regimes, or GPU types.

## 6. Limitations

Several limitations define the scope of the conclusions:

1. **Counterfactual capacity assumption.** The experiment assumes compute pressure scales linearly with a reference GPU count. It does not observe actual utilization after changing allocations.
2. **Aggregate telemetry.** The final policy input is an hourly aligned aggregate, not request-level arrival and completion data.
3. **No serving-quality measurements.** The evaluation does not report request throughput, queue depth, queue waiting time, p50/p95/p99 latency, or SLO violations.
4. **No physical resource or cost measurements.** It does not establish physical GPU removal, energy or power savings, cloud-cost reduction, or operator overhead.
5. **Modelled forecast issuance.** Issue timestamps are derived from the hourly table and are not recorded timestamps from a deployed online forecasting service.
6. **Short evaluation window.** The held-out interval has 47 observations per GPU group. It is too short to establish robust generalization or long-run calibration.
7. **Subsystem integration boundary.** Multi-model placement, migration, reservation, and robustness modules exist as separate research components but are not composed into this final Alibaba capacity-policy replay.
8. **External preparation dependency.** The final experiment consumes a prepared aligned hourly file. The results depend on that input and its preprocessing provenance.

These limitations rule out claims that GPUFlux has demonstrated production inference efficiency or maintained latency requirements.

## 7. Conclusion and future work

On the selected 168-hour Alibaba MaaS 2026 telemetry slice, both adaptive policies reduced the counterfactual capacity-time proxy relative to the static reference. Reactive allocation achieved the lowest proxy capacity total. Predictive allocation used more proxy capacity than reactive allocation but recorded fewer target and proxy physical-capacity exceedances. The experiment therefore demonstrates a measurable trade-off within a chronological, held-out aggregate telemetry replay.

The result is a research finding about a proxy-based capacity policy, not a deployment result. The next evidence required for physical-savings or serving-quality claims is a controlled serving experiment or defensible counterfactual study with hardware telemetry and request-level instrumentation. Such an evaluation should record actual GPU allocation and utilization, request arrivals and completions, queueing, throughput, tail latency, model-loading and migration overhead, and explicit SLO outcomes. Broader temporal windows and additional workload regimes are also needed to test forecast and policy robustness.

GPUFlux should currently be characterized as a research prototype with several experimental subsystems and one completed trace-driven aggregate capacity-policy evaluation.

## References

[1] Alibaba Cluster Trace 2026 MaaS/xMaaS dataset, project dataset repository: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas.

[2] *Model-as-a-Service in the Wild: Characterizing Production LLM Inference Clusters at Scale*. ACM SIGOPS ATC 2026. DOI: https://doi.org/10.1145/3828523.3857044.

## Reproducibility artifacts

The final experiment exports:
- `gpuflux_final_2026_policy_detail.csv`
- `gpuflux_final_2026_policy_summary.csv`
- `gpuflux_final_2026_forecast_summary.csv`
- `gpuflux_final_2026_margin_calibration.csv`
- `gpuflux_final_2026_temporal_manifest.csv`

The repository includes `experiments/audit_final_2026_outputs.py` to check the exported files. The Kaggle audit output reported commit `dfdd8f4c8bb266a38cfafab44fadd5c33eea19c1` and status `PASS`. For an independent rerun, preserve the prepared aligned input, all five CSV outputs, the audit console output, and hashes of the input and output files.
