# Milestone 27: Temporal multi-model placement sensitivity

## Motivation
Milestone 26's predictive placement scored below reactive placement on its
synthetic replay (84.6% versus 100% served). The experiment used a next-step
forecast to choose the placement that immediately served current-step demand.
That timing mismatch makes the comparison unsuitable for judging predictive
control. Milestone 27 explicitly separates serving placement from requested
placement and activates changes only after a configured delay.

## Semantics
At step t, the currently active placement serves actual demand. After service:
- reactive sizing uses demand observed at t;
- predictive sizing uses the forecast issued at t for t+1, with per-model
  fallback to current demand when a forecast is missing;
- static sizing uses full-replay peak demand and is a clairvoyant reference.

A changed placement activates at t + 1 + load_delay_steps. The prior placement
continues serving until activation. Only one transition may be pending; requests
during a pending transition are ignored. The model checks each active placement
against per-GPU memory capacity.

## Sensitivity design
Evaluate perfect, 25% underforecast, and 25% overforecast conditions at load
delays of 0, 1, and 2 steps. Compare reactive and predictive policies under
identical demand, model footprints, GPU count, and per-GPU memory.

## Interpretation limits
This is a synthetic timing and placement experiment. The simulator does not
model transient memory overlap during loading, eviction/migration bandwidth,
GPU compute contention between co-located models, queueing, latency/SLOs,
forecast distributions, or Alibaba-derived per-application model residency.
The static policy is clairvoyant. Results are not production savings or
evidence of general predictive superiority. A later milestone should add
transition resource accounting and a stronger tuned reactive controller.
