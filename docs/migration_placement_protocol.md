# Milestone 28: Migration-aware multi-model GPU placement

## Research question
How does transient memory feasibility change service and resource outcomes
when replicas must be loaded or evicted during placement transitions?

## Transition protocol
The active placement serves observed demand. Reactive sizing uses current
demand; predictive sizing uses the next-step forecast issued now. Each target
is checked per GPU. Make-before-break (MBB) retains old replicas while loading
new target replicas, and is allowed only if old plus newly loaded memory fits
on every GPU. Otherwise break-before-make (BBM) evicts replicas not retained
at the same GPU before loading. The target activates after the configured
loading delay. Only one transition may be pending; requests are not queued.

## Metrics
Served demand, shortfall, serving GPU-steps, resident replica-steps, MBB/BBM
transition counts, activations, and peak transient memory. Demand must equal
served plus shortfall, and transient memory must remain within each GPU budget.

## Limitations
Deterministic synthetic simulator; greedy placement, not optimal bin packing.
No loading bandwidth, partial progress, load failures, compute interference,
queueing, tail latency, SLOs, or real Alibaba model residency. Static placement
is a clairvoyant reference. Results are not production savings or generalized
evidence of predictive superiority.
