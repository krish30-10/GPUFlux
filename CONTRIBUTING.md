# Contributing to GPUFlux

Thanks for helping improve GPUFlux. The project is a research prototype; reproducibility and accurate evidence boundaries are part of the implementation.

## Development setup

- Python 3.10+
- Git

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test,analysis]"
```

Run the test suite from the repository root:

```bash
pytest -q
```

## Working on experiments

1. Start from the relevant research branch and create a focused feature branch.
2. Keep each experiment's input data, assumptions, temporal split, configuration, and output schema explicit.
3. Use only information available at the simulated decision time; add tests for temporal leakage where relevant.
4. Keep Alibaba aggregate telemetry replay separate from synthetic request-driven simulation and from other Kaggle experiments.
5. Label measured, derived, synthetic, and counterfactual values in code, CSV schemas, plots, and documentation.
6. Do not commit raw datasets, model weights, secrets, virtual environments, or bulky generated outputs.
7. Preserve negative results and prior experiment artifacts when reorganizing the project.

## Pull requests

A useful pull request should include:

- A concise statement of the research or engineering question.
- The exact modules, protocols, and experiment entry points changed.
- Tests added or updated and the local test result.
- Data provenance, configuration, seed, split, and code commit for new results.
- A short limitations section explaining what the experiment does not establish.

Do not claim physical GPU savings, request latency, throughput, energy, or SLO improvements from aggregate telemetry replay. Synthetic simulator outcomes must be described as simulation results, not Alibaba production measurements.

## Style

- Follow the surrounding Python style and use type hints for public interfaces.
- Keep policy logic in reusable `src/gpuflux/` modules and experiment orchestration in `experiments/`.
- Keep research protocols in `docs/`; link them from the documentation index.
- Prefer small, focused commits over broad unrelated rewrites.
