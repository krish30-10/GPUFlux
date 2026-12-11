
# GPUFlux — Evaluation Results

This package contains the current GPUFlux experimental evaluation outputs.

## Policy evaluation
- final_baseline_comparison.csv:
  Comparison of Static 100%, Fixed 10%, and GPUFlux policies.
- final_gpu_flux_policies.csv:
  Final selected policy metrics for App42c7, Decode, and Prefill.

## Forecasting and event detection
- forecasting_results.csv:
  Forecasting baseline results.
- spike_detection_results.csv:
  App42c7 spike-detection comparison.

## Robustness experiments
- burst_common_window_results.csv:
  30% burst experiments using a common set of start positions.
- burst_boundary_inclusive_results.csv:
  30% burst experiments using every valid start position.

The burst-reserve experiments are sensitivity tests. They do not
replace the frozen final policy comparison.

## Reproducibility files
- gpuflux_config.json:
  Recorded experimental configuration.
- gpuflux_final_allocations.npz:
  Saved 96-hour final allocation sequences.
- gpuflux_validation_data.npz:
  Corresponding observed validation demand sequences.

## Important limitations
- Results are based on the Alibaba production trace and a simulated
  KV-cache pool allocation policy.
- Pool percentages are not measurements of physical GPU-memory savings.
- Synthetic burst scenarios are stress tests, not observed production
  demand events.
- The package records experimental outputs; it does not by itself
  constitute an independent rerun of the full experiment.
