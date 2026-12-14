# Milestone 30: Forecast calibration and safety-margin sensitivity

## Research question
When demand lies near integer replica thresholds, how do forecast bias and a
multiplicative safety margin affect service shortfall, allocated compute, and
migration memory feasibility?

## Design
A synthetic alternating chat/embed workload uses demand 5 units per active
model and 4 compute units per replica. This makes the forecast factor change
the integer replica request: a 25% underforecast yields 3.75 units (one
replica), while the unbiased forecast yields 5 units (two replicas). Each
replica consumes one GPU's 8 GiB budget, and the configuration has two GPUs.
Forecast factors are 0.75, 1.0, and 1.25; safety margins are swept; load delays
are 0, 1, and 2 steps.

## Metrics
Served fraction, shortfall, allocated and unused compute-steps, serving
GPU-steps, resident replica-steps, migration modes, activation count, service
gaps, and peak transient memory. Demand accounting and per-GPU memory limits
are asserted for every run.

## Interpretation guardrails
The safety margin is a fixed multiplicative hedge, not a learned calibration
method. The scenario is constructed to expose threshold effects and is not an
empirical forecast-error distribution. Results cannot establish production
savings, optimal margins, or generalized predictive superiority.

## Next validation
Compare margin policies against a validation-selected margin on a temporally
held-out workload; avoid selecting margins on the same evaluation interval.
