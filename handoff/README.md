# Historical GPUFlux experiment handoff

This directory preserves an earlier Kaggle notebook and its associated evaluation outputs as a historical experiment record. It is intentionally kept separate from the final Alibaba MaaS 2026 telemetry-policy replay, the reusable simulator source, and the later GenTD26 GPU-P95 research track.

## Contents

- Policy, forecasting, spike-detection, and burst-sensitivity CSV summaries.
- Saved configuration and allocation/validation arrays.
- Figures exported as PNG/PDF.
- The original valid Jupyter notebook `gpuflex2 (1).ipynb`.

## Additional recovered source export

The Kaggle backup also contained `Kaggle_notebook/__notebook_source__.ipynb`. Despite its extension, it is plain Python source (not notebook JSON), 26,171 lines long, and includes many absolute Kaggle filesystem paths. It is retained in the original Kaggle backup and is not treated as an executable repository notebook or portable module. See [the backup recovery audit](../docs/backup_recovery_audit.md) for validation details.

The simulator source and tests from the backup were compared against current GitHub `main` and match byte-for-byte; the backup test suite passed 26 tests. Re-copying those files is unnecessary.

## Provenance and interpretation

These artifacts document an earlier simulated KV-cache pool allocation policy using Alibaba-derived context and synthetic burst stress scenarios. They are not the canonical final 2026 telemetry-policy outputs.

- Pool percentages are not measurements of physical GPU-memory savings.
- Synthetic burst scenarios are stress tests, not observed production demand events.
- The bundle does not independently reproduce the full experiment without its original source inputs and environment.
- Do not merge these results with request-driven simulator results, the final aggregate capacity-policy replay, or GenTD26 GPU-P95 results.

The bundle is retained for provenance and historical comparison. New reproducible experiments should place reusable code in `src/gpuflux/`, runners in `experiments/`, protocols in `docs/`, and generated outputs outside the source tree unless a small artifact is necessary for a documented result.
