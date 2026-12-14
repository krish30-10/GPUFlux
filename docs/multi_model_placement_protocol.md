# Milestone 26: Synthetic multi-model memory placement

## Purpose
Move beyond one-model-per-GPU scaling and test whether model-level demand
signals can guide feasible co-location of multiple model replicas on each GPU.

## Model
Each model has a fixed memory footprint (GiB) and compute service capacity
per replica per step. Each GPU has a fixed memory budget. A model replica is
placed only when its full memory footprint fits; multiple distinct models may
share a GPU. Replicas are capped at the physical GPU count per model.

## Policies
- **Reactive:** choose replica counts from demand observed in the current step.
- **Predictive:** choose replica counts from the next-step forecast supplied
  with the current step; missing forecasts fall back to current observations.
- **Static:** reserve enough replicas for each model's peak demand over the
  complete replay. This is a clairvoyant upper-bound reference, not a deployable
  online policy.

The packing heuristic prioritizes compute demand relative to replica capacity,
then memory footprint, and uses best-fit remaining memory with deterministic
tie-breaking. If requested replicas cannot fit, unmet demand is reported.

## Metrics
Report demand served, shortfall, serving GPU-steps, resident replica-steps,
and peak per-GPU memory use. Every row must obey per-GPU memory limits and
demand = served + shortfall.

## Explicit limitations
This milestone is a placement-feasibility baseline only. It does not yet model
model loading or eviction delay, migration, GPU compute contention between
co-located models, request queues, latency/SLOs, energy, forecast error, or
Alibaba-derived per-application memory footprints. The static policy uses
whole-replay peak demand and is intentionally optimistic. Results are
synthetic diagnostics, not production savings or evidence of superiority.

## Next validation
Add controlled forecast-error and burst scenarios, then introduce load/eviction
latency and migration costs before claiming an online scheduling contribution.
