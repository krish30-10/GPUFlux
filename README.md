# GPUFlux

**Predictive, workload-aware resource orchestration for multi-model LLM inference.**

GPUFlux is a research prototype for studying GPU allocation, model placement, and predictive resource management under changing workloads. The repository contains several related but deliberately separate research tracks. Their data sources and evidence must not be conflated.

> **Evidence status:** The completed Alibaba MaaS 2026 evaluation is a trace-driven, counterfactual capacity-policy replay. It does not measure physical GPU savings, request throughput, request latency, queueing, energy, or production SLOs. The request-driven simulator uses explicitly synthetic workloads. See [the experiment-track guide](docs/experiment_tracks.md).

## Research tracks

1. **Primary: Alibaba MaaS telemetry replay.** Forecasting and policy evaluation over aggregate, observed GPU telemetry. The final evaluation and its limitations are documented in [the research report](docs/final_2026_research_report.md).
2. **Separate: request-driven discrete-event simulator.** Controlled experiments using synthetic arrivals and service-time assumptions. These results are not Alibaba request-level measurements.
3. **Separate: placement, migration, and uncertainty-policy experiments.** Tested modules and protocols for memory-aware placement, migration delay, deadline reservation, calibration, and policy robustness. Each experiment has its own assumptions and evidence boundary.
4. **Kaggle GenTD26 GPU-P95 experiments.** A separate 284-observation forecasting/scheduling line was explored outside this repository. Its executable source notebook/scripts, input provenance, and complete output bundle are not present on this branch yet; its results are therefore not part of the reproducible GitHub benchmark.

Read [docs/experiment_tracks.md](docs/experiment_tracks.md) before combining or citing results.

## Current research status

- Alibaba MaaS 2026 telemetry ingestion, forecasting, chronological validation, and aggregate capacity-policy replay are implemented and documented.
- A row-level output audit is available at `experiments/audit_final_2026_outputs.py`.
- The discrete-event simulator and multiple placement/migration policy modules are implemented with unit tests.
- The final Alibaba result is a **counterfactual capacity proxy**, not a physical allocation or serving-quality measurement.
- Independent workload generalization and controlled real-serving validation remain open research requirements.

The final Alibaba replay reports lower capacity-time proxies for adaptive policies than for a static reference on the evaluated held-out slice. The predictive policy uses more proxy capacity than the reactive policy but has fewer above-target and above-capacity proxy steps. These results and their assumptions are reported in [docs/final_2026_research_report.md](docs/final_2026_research_report.md); they must not be restated as measured GPU savings or SLO improvements.

## Quick start

Python 3.10 or newer is required.

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[test,analysis]"
pytest -q
```

The `pyproject.toml` is the canonical dependency and packaging configuration. The root `requirements.txt` is retained as a compatibility install entry point.

## Reproducing the final Alibaba evaluation

Follow [docs/final_2026_validation_protocol.md](docs/final_2026_validation_protocol.md) for data preparation, temporal splits, forecast generation, policy replay, and expected outputs.

Audit the five generated CSV files before using them:

```bash
python experiments/audit_final_2026_outputs.py --input-dir /path/to/kaggle/outputs
```

The audit checks row counts, timestamp alignment, temporal partitions, and arithmetic consistency. It cannot validate counterfactual assumptions or establish physical GPU savings.

For the earlier evidence-consolidation workflow, see [docs/alibaba_research_evidence.md](docs/alibaba_research_evidence.md).

## Repository layout

```text
GPUFlux/
├── .github/workflows/       # Continuous integration
├── docs/                    # Research protocols, evidence, architecture
├── experiments/             # Reproducible experiment and audit entry points
├── handoff/                 # Historical notebook/results archive
├── src/gpuflux/              # Reusable simulator, telemetry, and policy modules
├── tests/                    # Unit and evaluation tests
├── pyproject.toml            # Canonical package/build/dependency configuration
├── requirements.txt          # Compatibility installer
└── README.md
```

## Data and artifact policy

- Do not commit raw Alibaba trace files, credentials, model weights, or local environment files.
- Keep generated experiment outputs outside the source tree unless a small, explicitly versioned artifact is necessary to reproduce a documented claim.
- Record source-data provenance, code commit, configuration, random seed, temporal split, and output hashes for every reported experiment.
- Keep observed measurements, derived features, synthetic inputs, and counterfactual outputs explicitly labelled.
- Historical files in `handoff/` are preserved as an archive; they are not automatically the canonical final evaluation.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup, tests, experiment hygiene, and pull-request expectations. See [docs/README.md](docs/README.md) for the documentation index.

## License

No license has been selected. Until a license is added, all rights are reserved by default; do not assume the repository is open for reuse.
