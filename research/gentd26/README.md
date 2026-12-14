# GenTD26 GPU-P95 research track

GenTD26 is a separate GPU-P95 workload reconstruction, forecasting, and predictive-provisioning experiment. Keep it distinct from the Alibaba MaaS aggregate-telemetry replay and the synthetic request-driven simulator.

## Repository implementation

Selected components from the original notebook are now available as an importable package:

| Module | Purpose |
|---|---|
| `src/gpuflux/gentd26/data.py` | Validate eight source CSVs and reconstruct the 57-second workload trace |
| `src/gpuflux/gentd26/forecasting.py` | Weighted EWMA/GPUFlux forecast and past-only adaptive bias correction |
| `src/gpuflux/gentd26/scheduling.py` | V2 replica scheduler with bounds, provisioning delay, and confirmed scale-down |
| `src/gpuflux/gentd26/statistics.py` | Non-circular moving-block bootstrap and Holm correction |

Command-line entry points:
- `experiments/gentd26/reconstruct_workload.py`
- `experiments/gentd26/run_v2.py`

These modules are selected, tested refactorings. They are not a complete modular port of every V1–V2.6 experiment, and CI's synthetic fixtures do not establish full-data reproducibility.

## Reconstruct the workload

The reconstruction runner expects these eight CSV files in one input directory:

| File | Required columns |
|---|---|
| `qps.csv` | `timestamp_anon`, `value`, `request_type` |
| `queue_size_raw_anon.csv` | `timestamp_anon`, `value` |
| `queue_rt_raw_anon.csv` | `timestamp_anon`, `value` |
| `pod_gpu_duty_cycle_anon.csv` | `timestamp_anon`, `value` |
| `pod_gpu_memory_used_bytes_anon.csv` | `timestamp_anon`, `value` |
| `model_predict_data_anon.csv` | `timestamp_anon`, `value` |
| `pipeline_inference_data_anon.csv` | `timestamp_anon`, `value` |
| `basemodel_update_latency_anon.csv` | `timestamp_anon`, `value` |

Run from the repository root:

```bash
python experiments/gentd26/reconstruct_workload.py \
  --data-dir /path/to/gentd26_csvs \
  --output-dir outputs/gentd26/workload
```

Outputs:
- `genTD26_validated_workload.csv`
- `genTD26_correlation.csv`
- `reconstruction_metadata.json`

The trace uses 57-second bins by default. The source data must be obtained separately from the approved source. Raw data are not committed. Preserve the dataset revision, terms, input file names, and SHA-256 checksums for reproducibility.

## Run V2 scheduling

Prepare a chronological prediction CSV with the following columns:

- `time_bin` — unique time-bin identifier
- `actual_gpu_p95` — observed GPU P95 for the interval
- `p95_ewma` — EWMA forecast
- `p95_gpuflux_predictive` — GPUFlux predictive forecast

Run:

```bash
python experiments/gentd26/run_v2.py \
  --predictions /path/to/temporal_forecasting_predictions.csv \
  --output-dir outputs/gentd26/v2
```

Optional flags:
- `--thresholds 30 40 50 60 70` — per-replica capacity thresholds.
- `--delays 0 1 2 3` — provisioning delays in 57-second intervals.

Outputs:
- `v2_scheduling_results.csv`
- `v2_decision_trace.csv`
- `v2_forecasts.csv`

The metrics are simulation outputs derived from the supplied prediction series. They are not measurements of production GPU allocation, physical GPU savings, energy, serving latency, throughput, or SLOs.

## Notebook provenance and validation status

The original user-provided notebook contains 785 cells; GenTD26 occupies cells 721–772 (52 code cells). The notebook's source map, cell-stage inventory, static extraction checks, and known stored errors are documented in [the recovery map](../../docs/gentd26_notebook_recovery.md).

The extracted notebook section includes dataset discovery, audit and temporal alignment, workload reconstruction, forecast preparation, V2 scheduling, V2.2 uncertainty-aware provisioning, V2.3 chronological holdout validation, V2.4 robustness, V2.5 bootstrap sensitivity, V2.6 statistical validation, and final consolidation.

Two stored execution errors need investigation before claiming a clean end-to-end rerun:
- Cell 734: `KeyError: 'total_qps'`
- Cell 749: `TypeError: Object of type int64 is not JSON serializable`

V2.6.1 is unavailable/not generated in the inspected notebook consolidation. Do not invent or report it as completed.

The original notebook and verbatim recovery archive were supplied separately; the large output-bearing notebook and raw data are not duplicated in this Git repository. Preserve the original unchanged. The committed package is the maintainable implementation path for the selected components.

## Migration and reporting rules

1. Pin the source dataset revision, input filenames, schema, units, and checksums.
2. Keep raw or licensed datasets outside Git unless redistribution permission and repository size are confirmed.
3. Keep chronological splits and ensure calibration uses only residuals available before each decision time.
4. Record configuration, random seed, dependency versions, source commit, and output hashes.
5. Validate intermediate and final outputs against the original notebook before claiming exact reproduction.
6. Keep V1, V2, V2.1, V2.2, V2.3, V2.4, V2.5, V2.6, and any future corrected-inference version distinguishable; do not infer missing artifacts.
7. Keep GenTD26 metrics separate from other GPUFlux tracks and describe them as simulation or forecast metrics where appropriate.
