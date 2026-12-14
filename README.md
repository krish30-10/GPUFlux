# GPUFlux

**Predictive, workload-aware resource orchestration for multi-model LLM inference.**

GPUFlux is a research codebase for studying GPU resource forecasting, capacity policies, model placement, and workload-aware scheduling. It contains multiple research tracks with different datasets and evidence boundaries. Read [Experiment tracks and evidence boundaries](docs/experiment_tracks.md) before comparing or citing results.

[![Tests](https://github.com/krish30-10/GPUFlux/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/krish30-10/GPUFlux/actions/workflows/ci.yml)

## Research tracks

| Track | What it contains | Evidence boundary |
|---|---|---|
| **Alibaba MaaS 2026 telemetry replay** | Forecasting and policy replay over aggregate GPU telemetry | Observed aggregate telemetry plus counterfactual capacity/pressure proxies; not request-level serving measurements |
| **Request-driven simulator** | Discrete-event simulation with synthetic arrivals, service times, model footprints, and placement policies | Simulation results under explicit synthetic assumptions |
| **GenTD26 GPU-P95** | 57-second workload reconstruction, GPU-P95 forecasting, hybrid forecast correction, V2 replica scheduling, and statistical utilities | A separate dataset and experiment track; the committed modules are selected, tested refactorings, not a complete reproduction of every notebook experiment |
| **Placement, migration, and uncertainty policies** | Reusable policy modules and research protocols | Each experiment must be interpreted using its own documented assumptions and validation |

The primary Alibaba MaaS evaluation is a trace-driven, counterfactual capacity-policy replay. It does **not** measure physical GPU savings, request throughput, request latency, queueing, energy, or production SLOs. The request-driven simulator uses explicitly synthetic workloads. GenTD26 results must not be combined with either track. See [the final Alibaba report](docs/final_2026_research_report.md) and [the track guide](docs/experiment_tracks.md).

## Quick start

**Requirements:** Python 3.10 or newer and Git.

### 1. Clone the repository

```bash
git clone https://github.com/krish30-10/GPUFlux.git
cd GPUFlux
```

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install GPUFlux and development dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[test,analysis]"
```

The editable install makes the `gpuflux` package importable from the checkout. The `test` extra installs pytest; the `analysis` extra installs the plotting and analysis dependencies. The canonical dependency configuration is in `pyproject.toml`.

### 4. Run the test suite

```bash
python -m pytest -q
```

CI builds the package and runs the test suite on Python 3.10, 3.11, and 3.12. The root `requirements.txt` is retained as a compatibility entry point for environments that use `pip install -r requirements.txt`.

## GenTD26 GPU-P95 workflow

The GenTD26 implementation lives in `src/gpuflux/gentd26/`. It is deliberately separate from the Alibaba MaaS replay and synthetic request-driven simulator.

### Implemented components

- **Workload reconstruction:** combines eight source CSVs into aligned 57-second time bins and writes a validated workload CSV, Spearman correlation matrix, and reconstruction metadata.
- **Hybrid forecasting:** weighted EWMA and GPUFlux predictive forecasts (default weights 0.5 / 0.5).
- **Adaptive bias correction:** estimates correction from prior-interval forecast errors only.
- **V2 scheduler:** bounded replica allocation, provisioning delay, and confirmation-based scale-down.
- **Statistics:** non-circular moving-block bootstrap and Holm step-down p-value adjustment.

These are tested, selected components. They do not constitute a complete port or independent reproduction of every V1–V2.6 notebook experiment. The notebook's recorded errors and evidence limitations are documented in [the recovery/source map](docs/gentd26_notebook_recovery.md). V2.6.1 remains unavailable/not generated unless its corrected-inference artifact is produced and verified.

### Reconstruct the 57-second workload

Place the eight input CSVs in one directory:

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

The runner writes:
- `genTD26_validated_workload.csv`
- `genTD26_correlation.csv`
- `reconstruction_metadata.json`

The input files are not bundled with the package and raw/licensed data should not be committed to Git. Obtain them from the approved source and retain the dataset revision, terms, and file checksums with each experiment. The reconstruction expects numeric `timestamp_anon` and `value` fields; the QPS `request_type` values are classified by the `API` and `Generative` labels.

### Run the extracted V2 scheduler

Prepare a chronological prediction CSV with these columns:

- `time_bin` — unique time-bin identifier
- `actual_gpu_p95` — observed GPU P95 for that interval
- `p95_ewma` — EWMA forecast
- `p95_gpuflux_predictive` — GPUFlux predictive forecast

Then run:

```bash
python experiments/gentd26/run_v2.py \
  --predictions /path/to/temporal_forecasting_predictions.csv \
  --output-dir outputs/gentd26/v2
```

Optional configuration flags:
- `--thresholds 30 40 50 60 70` — per-replica capacity thresholds (default shown).
- `--delays 0 1 2 3` — provisioning delay in 57-second intervals (default shown).

The runner writes `v2_scheduling_results.csv`, `v2_decision_trace.csv`, and `v2_forecasts.csv`. These are simulation outputs based on the supplied prediction series; they are not measurements of production GPU allocation or serving quality.

For module APIs and source provenance, see [research/gentd26/README.md](research/gentd26/README.md) and [the notebook recovery map](docs/gentd26_notebook_recovery.md).

## Reproducing the Alibaba MaaS evaluation

Follow [the final 2026 validation protocol](docs/final_2026_validation_protocol.md) for data preparation, chronological splits, forecast generation, policy replay, and expected outputs.

Audit the five generated CSV files before using them:

```bash
python experiments/audit_final_2026_outputs.py \
  --input-dir /path/to/kaggle/outputs
```

The audit checks row counts, timestamp alignment, temporal partitions, and arithmetic consistency. It cannot validate counterfactual assumptions or establish physical GPU savings. For the evidence-consolidation workflow, see [Alibaba research evidence](docs/alibaba_research_evidence.md).

## Repository layout

```text
GPUFlux/
├── .github/workflows/       # CI on Python 3.10, 3.11, and 3.12
├── docs/                    # Research reports, protocols, and documentation index
├── experiments/             # Experiment runners and output audits
│   └── gentd26/              # GenTD26 workload and V2 runner scripts
├── handoff/                 # Historical simulator/result archive
├── research/gentd26/         # GenTD26 provenance and migration notes
├── src/gpuflux/              # Importable simulator, telemetry, and policy modules
│   └── gentd26/              # GenTD26 reconstruction, forecasting, scheduler, statistics
├── tests/                   # Unit and evaluation tests
├── tools/                   # Research support utilities
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml            # Package metadata and dependencies
├── requirements.txt          # Compatibility installer
└── README.md
```

## Reproducibility and data hygiene

- Keep raw datasets, credentials, model weights, virtual environments, and local output directories out of Git.
- Record dataset provenance/revision, file checksums, code commit, configuration, random seed, temporal split, and output hashes for every reported experiment.
- Preserve chronological evaluation and ensure forecast calibration uses only information available at the decision time.
- Label observed, derived, synthetic, and counterfactual values in code, tables, plots, and documentation.
- Preserve original notebooks and source exports unchanged; treat extracted modules as refactorings until independently validated against the original.
- Do not infer production GPU savings, energy, serving latency, throughput, or SLO improvements from offline replay or simulation metrics.

## Documentation and contribution

- [Documentation index](docs/README.md)
- [Experiment tracks and evidence boundaries](docs/experiment_tracks.md)
- [GenTD26 recovery and source map](docs/gentd26_notebook_recovery.md)
- [Contributing guide](CONTRIBUTING.md)
- [Security policy](SECURITY.md)

## License

GPUFlux is distributed under the [MIT License](LICENSE). See the license file for the exact terms.
