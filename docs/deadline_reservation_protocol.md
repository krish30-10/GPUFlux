# Milestone 39 — Deadline-aware predictive capacity reservation

## Research question

Can explicit, deadline-indexed GPU memory reservations improve placement readiness while preserving the currently serving placement, cancelling obsolete reservations, and rejecting reservations that exceed per-GPU transient memory?

## Mechanism

At step t, the controller receives a forecast issued at t for demand expected at t + d + 1, where d is the configured loading delay. It computes the desired replica count using the existing deterministic demand-priority packer, then constructs a deadline target that:
1. Retains compatible replicas in their current GPU locations.
2. Treats every currently resident replica as occupied until activation, even if it will be removed from the target.
3. Places additional replicas only on GPUs with genuinely free transient memory.
4. Rejects the reservation if active replicas plus the additions exceed any GPU's memory budget.

An accepted reservation occupies transient memory while the previous placement continues serving. At each subsequent issuance, the target is refreshed. If the new forecast implies a different target before the deadline, the old reservation is cancelled and its reserved memory is released; the controller may then attempt a new reservation from the refreshed forecast. At the deadline, the reserved target becomes active.

The mechanism deliberately uses make-before-break only. It rejects a reservation rather than silently evicting the currently serving model. This is a conservative admission-control design, not an assertion that all real workloads can be served with make-before-break.

## Experimental design

- Controlled alternating chat/embed workload.
- Forecast scenarios: perfect, 25% underforecast, and 25% overforecast.
- Loading delays: 0, 1, and 2 steps.
- Baselines: reactive, lead-time-aligned predictive, and Milestone 38 delay-aware selective placement. All forecast-driven policies receive the same forecast issued at t for demand expected at t + d + 1.
- Reservation policy: deadline-aware reservation with per-step forecast refresh and cancellation.
- Identical model specifications, GPU count, per-GPU memory, demand sequence, and forecast scenario across matched policy comparisons.

The forecasts are synthetic issuance-time inputs derived from the known workload pattern to isolate reservation and cancellation mechanics. They are not telemetry-trained forecasts and must not be interpreted as a production controller reading future realized demand.

## Metrics

Served fraction, total demand/served/shortfall, service-gap steps, reservation creations, memory rejections, cancellations and fulfillments, active reservation steps, reserved-memory GiB-steps, serving GPU-steps, resident replica-steps, and peak transient memory.

## Invariants

- Demand = served + shortfall.
- Active plus reserved memory never exceeds per-GPU capacity.
- A cancelled reservation releases its reserved memory.
- A rejected reservation does not evict the active serving placement.
- Reservation fulfillment is counted independently of any new reservation request made in the same step.

## Limitations

The simulator does not model real model loading bandwidth, partial load progress, transfer contention, queueing, request latency, tail SLOs, load failures, compute interference, energy, or dollar cost. It uses deterministic synthetic demand and greedy packing. Reservation GiB-steps are an accounting proxy, not measured hardware utilization. No production SLO, GPU savings, or generalized predictive superiority claim is supported.

## Reproduction

    python -m pytest -q tests
    python experiments/evaluate_deadline_reservations.py --output-dir /kaggle/working

Outputs:
- gpuflux_m39_reservation_detail.csv
- gpuflux_m39_reservation_summary.csv

## Completion criteria

All tests pass; reservation creation, cancellation, fulfillment and memory rejection are exercised; invariants hold; and matched policy outputs are generated for all scenario/delay combinations. Research conclusions must follow the resulting measurements rather than software tests alone.
