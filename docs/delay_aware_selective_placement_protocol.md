# Milestone 38 — Delay-aware selective risk placement

## Research question

Can a selective placement controller use a forecast issued for the expected migration-completion time to reserve capacity before a model transition, and does this improve service under nonzero loading delay compared with reactive, one-step predictive, and existing selective-disagreement placement?

## Motivation from Milestone 37

Milestone 37 passed its software suite but did not meet the predeclared 95% calibration service floor. Its selected synthetic calibration candidate had a worst-case served fraction of 80.56%. In the held-out 25% underforecast scenario, the existing selective-disagreement policy served 94.44% at zero loading delay and 75.00% at one-step delay, while the selected uncertainty-aware demand envelope served 66.67% and 42.22%, respectively. These results motivate a focused migration-delay experiment; they do not establish a general advantage for selective scheduling.

## Controller

At step t, the controller receives:
- current per-model demand;
- a lead-time forecast issued at t for expected demand at t + d + 1;
- configured migration loading delay d.

It computes the normalized L1 distance between the lead-time forecast and current demand, divided by max(total current demand, 1), then multiplies by (d + 1).

If the score is at least the predeclared review threshold, the lead-time forecast is used to request placement. Otherwise, current demand is used. The migration simulator then applies its existing make-before-break / break-before-make memory checks and activates the request according to its loading-delay model.

The lead-time forecast is not the same as the one-step forecast used by the existing selective policy. It is an explicit input to this controller and must be generated from information available at issuance time in any real system. The included experiment creates it from a controlled synthetic workload solely to test the timing mechanism. It must not be interpreted as a deployable forecaster or a live scheduler reading future realized demand.

## Experimental design

- Alternating synthetic chat/embed bursts.
- Forecast factors: perfect, 25% underforecast, and 25% overforecast.
- Migration delays: 0, 1, and 2 steps.
- Baselines: reactive, one-step predictive, and Milestone 35.1 selective disagreement (threshold 0.5).
- Delay-aware selective review thresholds: 0.5, 1.0, and 2.0.
- Same model sizes, GPU count, memory capacity, demand sequence, and simulator for each matched scenario/delay comparison.
- Thresholds are reported as a sensitivity sweep. No threshold is selected using held-out results.

## Metrics

Served fraction, total demand/served/shortfall, service-gap steps, pending placement demand steps, serving GPU-steps, resident replica-steps, migration modes, placement activations, peak transient memory, review steps, fallback steps, capacity-reservation steps, and forecast horizon.

## Guardrails

- Demand accounting must satisfy demand = served + shortfall.
- Transient memory must remain within per-GPU capacity.
- Baselines and delay-aware policy must use identical demand sequences.
- The lead forecast's horizon must match the simulator activation timing.
- The experiment must retain all scenario/delay/threshold combinations.
- No claims about production SLOs, latency, throughput, cost, energy, or safe GPU-count reductions.
- The 95% calibration service floor is not claimed as achieved by this experiment; this milestone is a controlled mechanism evaluation, not a substitute for telemetry-derived calibration.

## Reproduction

    python -m pytest -q tests
    python experiments/evaluate_delay_aware_selective_placement.py --output-dir /kaggle/working

Outputs:
- gpuflux_m38_delay_aware_detail.csv
- gpuflux_m38_delay_aware_summary.csv

## Completion criteria

All tests pass; the delay-aware policy stages a model before its synthetic activation step when the gate is active; gate behavior changes with migration delay; demand accounting and memory invariants hold; and the complete matched policy comparison is available for review. Research-performance conclusions must be based on the resulting experiment, not inferred from software tests.
