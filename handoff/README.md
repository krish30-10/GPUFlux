# Historical GPUFlux experiment handoff

This directory preserves an earlier Kaggle notebook and its associated evaluation outputs as a historical experiment record. It is intentionally kept separate from the final Alibaba MaaS 2026 telemetry-policy replay and from the reusable simulator source.

## Contents

- Policy, forecasting, spike-detection, and burst-sensitivity CSV summaries.
- Saved configuration and allocation/validation arrays.
- Figures exported as PNG/PDF.
- The original notebook `gpuflex2 (1).ipynb`.

## Provenance and interpretation

These artifacts document an earlier simulated KV-cache pool allocation policy using Alibaba-derived context and synthetic burst stress scenarios. They are not the canonical final 2026 telemetry-policy outputs.

- Pool percentages are not measurements of physical GPU-memory savings.
- Synthetic burst scenarios are stress tests, not observed production demand events.
- The bundle does not independently reproduce the full experiment without its original source inputs and environment.
- Do not merge these results with request-driven simulator results or the final aggregate capacity-policy replay.

The bundle is retained for provenance and historical comparison. New reproducible experiments should place reusable code in `src/gpuflux/`, runners in `experiments/`, protocols in `docs/`, and generated outputs outside the source tree unless a small artifact is necessary for a documented result.
