# GPUFlux: Alibaba telemetry replay — research evidence

**Status:** exploratory analysis, not a production deployment or a validated GPU-saving result. This record covers the research branch `research/alibaba-telemetry-replay`. The original Kaggle CSVs are not committed.

## Data and evaluation protocol

- Alibaba MaaS 2026 telemetry: seven days (days 140–146), 5-minute GPU measurements aggregated into 168 hourly observations for each of three GPU-type groups.
- Forecast evaluation: 120 one-hour-ahead predictions per type (hours 48–167), expanding-window training, comparing seasonal-naive, univariate Ridge, and application-aware Ridge with lagged application QPS.
- Adaptive selection: 24-hour trailing realised absolute errors; first 24 of the 120 test predictions serve as warmup, leaving **96** evaluated hours. Its MAEs must not be compared directly to full-120-hour MAEs.
- Policy replay: deterministic, hypothetical compute-pressure proxy with static, reactive and predictive policies. Forecast issuance at the preceding hourly observation is an **evaluation assumption** in the bridge, not independently verified forecast-generation metadata.
- Memory-safe allocation, request latency, throughput, SLOs, energy, placement, and actual cost are **not identified** by these aggregate measurements.

## Main observed forecast results

| Type | Univariate MAE (SM percentage points) | Application-aware MAE | App-aware relative MAE change | 24-hour paired block-bootstrap 95% interval for improvement |
|---|---:|---:|---:|---:|
| GPU-A | 0.4614 | 0.4286 | +7.09% improvement | +1.78% to +11.41% |
| GPU-B | 0.6695 | 0.6802 | −1.59% | −8.36% to +5.46% |
| GPU-C | 0.6674 | 0.6942 | −4.02% | −15.09% to +6.05% |

Bootstrap: 5,000 circular moving-block resamples. For GPU-A, intervals exclude zero at 24-, 36- and 48-hour blocks but **include zero at 6 and 12 hours**. No GPU-B/C tested interval excludes zero. These are sensitivity analyses on only five test days, not deployment-level generalisation claims.

Application-aware GPU-A MAE improvement by **previous-hour** QPS tercile: low +21.83%, medium +0.65%, high +5.51%. Tercile boundaries were computed retrospectively from the test period, so this is a descriptive diagnostic, not a deployable selection rule.

## Adaptive forecast selection (96 post-warmup hours per type)

| Type | Univariate MAE | Application-aware MAE | Adaptive MAE |
|---|---:|---:|---:|
| GPU-A | 0.4670 | **0.4411** | 0.4519 |
| GPU-B | **0.6815** | 0.7049 | 0.6876 |
| GPU-C | **0.6850** | 0.7365 | 0.7216 |

The exploratory 24-hour rolling-error selector did not beat the best fixed model for any GPU type.

## Hypothetical policy evaluation and observed memory

| Type | Median observed GPU allocation | Mean observed GPU memory utilisation | Static GPU-hours proxy | Reactive GPU-hours proxy | Predictive GPU-hours proxy |
|---|---:|---:|---:|---:|---:|
| GPU-A | 160 | 99.13% | 19,200 | 18,248 | 18,248 |
| GPU-B | 85 | 98.51% | 10,200 | 9,724 | 9,724 |
| GPU-C | 23 | 99.23% | 2,760 | 2,641 | 2,641 |

The policy scenario sets the reference allocation to each type's observed median and imposes an **assumed** floor of approximately 95% of that reference (152, 81, and 22 GPUs). Both dynamic policies simply reach the floor and have identical outcomes. The 4.3–5.0% capacity-time proxy reductions are **not feasible-GPU-removal estimates or verified savings**. Mean memory utilisation exceeds 98% for every group; per-device occupancy, model placement, memory migration, and feasibility of removal are unknown. Correlation between allocation and aggregate memory utilisation is not causal evidence.

Earlier 6-GPU-reference sensitivity experiments were illustrative and not calibrated to observed deployment scale. Changing target SM and assumed memory floors alters proxy outcomes, sometimes eliminating model differences entirely. No measured latency, energy, SLO, or cost improvements are claimed.

## Reproduce the evidence table

Prerequisites: Python 3.10+, pandas, and the six Kaggle-generated input CSVs. In the repository root:

```bash
python experiments/consolidate_research_evidence.py --input-dir /kaggle/working
```

The script validates model/policy coverage and evaluation-window lengths, then writes `gpuflux_consolidated_research_evidence.csv` into the input directory (or use `--output-dir`). It **does not** regenerate forecasts or policy experiments. Required files:

- `gpuflux_compute_pressure_forecast_metrics.csv`
- `gpuflux_paired_forecast_uncertainty.csv`
- `gpuflux_bootstrap_block_robustness.csv`
- `gpuflux_adaptive_forecast_summary.csv`
- `gpuflux_observed_scale_policy_results.csv`
- `gpuflux_memory_feasibility_diagnostics.csv`

For upstream policy replay, see `src/gpuflux/policies.py`, `src/gpuflux/policy_evaluation.py`, and `src/gpuflux/step16_policy_bridge.py`. The aligned hourly and Step 16 prediction CSVs are external Kaggle artifacts. Exact raw-trace-to-forecast regeneration still requires the original extraction/forecast notebook and source data; this script alone is **not an end-to-end reproduction**.

## Research boundary and next validation

The supported finding is **heterogeneous, regime-dependent forecasting accuracy**, with limited robustness for GPU-A, no consistent improvement for GPU-B/C, and no demonstrated advantage over reactive control at the conservative observed-scale proxy setting. Future work requires independent workloads/time windows, explicit forecast issue-time provenance, per-device memory/placement data, and request-level serving outcomes before claiming operational gains.
