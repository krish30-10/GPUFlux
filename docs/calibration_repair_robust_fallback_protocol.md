# Milestone 37 — Calibration repair and robust fallback

## Motivation

Milestone 36 passed its software tests but failed its predeclared calibration service floor: the selected configuration served only 80.56% against a 95% minimum. Its selection routine then minimized replica residency among all candidates when none was feasible. That is an invalid objective ordering for a service-constrained scheduler: it can prefer a low-resource but markedly service-poor policy.

## Change 1: service-first calibration selection

The calibration selector now follows this order:

1. If any candidate meets the predeclared minimum worst-case served fraction, restrict selection to those feasible candidates and minimize mean resident replica-steps.
2. If no candidate is feasible, maximize worst-case served fraction first.
3. Among equally service-performing infeasible candidates, minimize mean resident replica-steps.
4. Report feasible, selection_mode, the service constraint, and the remaining constraint shortfall.

An infeasible result is not relabelled as successful. It is an explicit calibration failure with the best service result found in the declared grid.

## Change 2: demand-envelope fallback

Milestone 36 discarded the issued next-step point forecast whenever uncertainty crossed the gate and sized only from current demand. During a model switch, this can remove the only signal that the next model is about to become active.

Milestone 37 changes the high-uncertainty fallback to a per-model demand envelope:

    size[m] = max(current_demand[m], issued_point_forecast[m])

When uncertainty is below the gate, the policy still uses:

    size[m] = max(0, issued_point_forecast[m] + multiplier * uncertainty[m])

This fallback is not a claim that the point forecast is correct. It is a conservative use of both available signals and must be tested against under- and overforecast stress. The migration simulator continues to enforce transient memory bounds and explicit make-before-break / break-before-make behavior.

## Experimental design

- Reuse the Milestone 36 calibration scenarios, candidate threshold/multiplier grid, held-out scenarios, GPU count, memory capacity, and load delays.
- Freeze the selected parameters using calibration only.
- Compare reactive, predictive, selective-disagreement, and uncertainty-aware demand-envelope policies on the same held-out scenarios.
- Report the calibration selection mode and whether the 95% service floor was actually met.
- Preserve all per-scenario held-out results; do not tune against held-out data.

## Required metrics and invariants

- Worst-case calibration served fraction and constraint shortfall.
- Mean resident replica-steps and serving GPU-steps.
- Held-out served fraction, shortfall, service gaps, migration modes and activation counts.
- Peak transient memory must not exceed configured GPU memory.
- Demand accounting must satisfy demand = served + shortfall.
- Every calibration candidate and held-out case must be retained in outputs.

## Scope limitations

The workload, forecast error factors, and uncertainty widths are synthetic. This milestone repairs selection logic and evaluates a fallback design; it does not derive calibrated uncertainty intervals from Alibaba telemetry, establish probabilistic coverage, or prove production latency, throughput, cost, energy, SLO, or safe GPU-count reductions.

## Reproduction

    python -m pytest -q tests
    python experiments/evaluate_uncertainty_aware_placement.py --output-dir /kaggle/working

Outputs:
- gpuflux_m37_calibration_grid.csv
- gpuflux_m37_heldout_comparison.csv
- gpuflux_m37_selected_policy.json

## Completion criteria

All tests pass; the selector is demonstrably service-first when no candidate is feasible; feasible candidates are resource-minimized only after meeting the service floor; fallback retains both current and issued demand; memory and demand invariants hold; and held-out comparisons remain separate from tuning.
