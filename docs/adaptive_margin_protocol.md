# Milestone 31: Validation-selected adaptive safety margins

## Research question
Can a multiplicative forecast safety margin selected using calibration scenarios
improve held-out service reliability without excessive compute allocation?

## Protocol
1. Candidate margins are fixed before evaluation: 0%, 10%, 25%, and 50%.
2. Calibration uses only two named synthetic forecast-bias scenarios (25%
   underforecast and unbiased), evaluated at zero loading delay.
3. The selector chooses the smallest margin whose worst-case calibration
   served fraction meets the predeclared 95% target. If none qualifies, it
   chooses the margin with the best worst-case calibration service, breaking
   ties toward the smaller margin.
4. The selected margin is frozen.
5. Held-out test scenarios use distinct names and factors (30% underforecast,
   20% underforecast, and 20% overforecast). They are evaluated at loading
   delays of 0, 1, and 2 steps.
6. The held-out test is compared with fixed 0%, 10%, 25%, and 50% margins.
   Test outcomes do not feed back into selection.

## Metrics
Served fraction, total shortfall, allocated and unused compute-steps, service
gaps, partial-service steps, and per-scenario/per-delay results.

## Leakage controls
The selection function accepts calibration rows and candidate margins only.
The evaluation wrapper rejects overlapping calibration/test scenario names.
The test result is generated after the selection result is fixed. No test
metric is used to select or retune the margin.

## Interpretation guardrails
This is a synthetic simulator protocol with hand-specified bias factors. The
calibration/test scenario split is a controlled holdout, not a real-world
temporal holdout or empirical forecast-error distribution. It cannot establish
production performance, an optimal margin, or generalization to unseen
workloads. A later study should calibrate on chronological telemetry residuals
and evaluate on a strictly later time window.

## Reproducibility
Run `experiments/evaluate_adaptive_margin.py`. The script writes separate
calibration, selection, held-out test detail, and held-out test summary CSVs.
