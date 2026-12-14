# Milestone 36 — Uncertainty-aware predictive GPU placement

## Research question

Can an uncertainty-aware controller improve the robustness of predictive,
migration-aware multi-model placement by using conservative forecast bounds
when confidence is adequate and reverting to current-demand placement when
uncertainty is too large?

## Policy

For model m at decision step t, the experiment receives a point forecast
f[m,t+1] and an absolute uncertainty width u[m,t+1] >= 0. It computes:

U_t = sum_m u[m,t+1] / max(sum_m f[m,t+1], 1).

- If U_t <= threshold, placement sizing uses
  max(0, f[m,t+1] + multiplier * u[m,t+1]).
- Otherwise, placement sizing falls back to current observed demand.

The resulting sizing signal is passed to the existing migration-aware simulator,
which accounts for load delay, make-before-break / break-before-make transitions,
and transient per-GPU memory feasibility.

The uncertainty values are supplied as inputs by the synthetic experiment. This
milestone does **not** estimate calibrated uncertainty from Alibaba aggregate
telemetry, nor does it establish a probabilistic coverage guarantee.

## Experimental design

### Calibration partition

- Nominal forecast factor: 1.00, uncertainty fraction 0.10.
- Mild underforecast: 0.90, uncertainty fraction 0.15.
- Mild overforecast: 1.10, uncertainty fraction 0.15.
- Candidate uncertainty thresholds: 0.10, 0.20, 0.35, 0.60, 1.00.
- Candidate upper-bound multipliers: 0, 1, 2.
- Load delays: 0 and 1 steps.
- Predeclared calibration service constraint: worst-case served fraction >= 0.95.

Among feasible candidates, selection minimizes mean resident-replica steps. If no
candidate meets the constraint, the least-bad candidate is selected and the
constraint failure must be reported.

### Held-out test partition

- 25% underforecast and overforecast.
- 25% underforecast with understated uncertainty.
- 25% overforecast with understated uncertainty.
- Load delays: 0 and 1 steps.

The selected configuration is frozen before held-out evaluation. It is compared
with reactive, always-predictive, and selective disagreement-gated placement.
Held-out scenarios must not be used to retune the threshold or multiplier.

## Metrics and guardrails

Report served fraction, shortfall, resident replica-steps, serving GPU-steps,
migration modes, activation count, peak transient memory, forecast-bound steps,
fallback steps, and normalized uncertainty.

Demand accounting must balance. Transient memory must not exceed the configured
GPU memory. Report the calibration selection and every held-out scenario,
including failures. Do not infer production throughput, latency, SLO, cost,
energy, or safe GPU removal from this synthetic simulator.

## Reproduction

python experiments/evaluate_uncertainty_aware_placement.py --output-dir /kaggle/working

Outputs:
- gpuflux_m36_calibration_grid.csv
- gpuflux_m36_heldout_comparison.csv
- gpuflux_m36_selected_policy.json

## Completion criteria

All tests pass; calibration and held-out partitions remain separate; one policy
configuration is selected using calibration only; every held-out stress case is
reported; demand and memory invariants hold; and interpretation distinguishes
synthetic uncertainty inputs from empirically calibrated forecast uncertainty.
