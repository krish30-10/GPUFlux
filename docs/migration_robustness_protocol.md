# Milestone 29: Forecast uncertainty × migration robustness

## Research question
Does predictive model placement retain a service advantage when forecasts are
biased and model loading takes multiple steps?

## Experimental design
A deterministic synthetic workload alternates demand between two models.
Each model consumes the full memory budget of one GPU, forcing a replacement
transition. Reactive placement sizes from current demand; predictive placement
uses a next-step forecast issued at the current step. Forecast scenarios apply
multiplicative factors (perfect, 25% underforecast, 25% overforecast). Loading
delays are swept independently.

## Reported outcomes
Served fraction, shortfall, serving GPU-steps, resident replica-steps,
make-before-break and break-before-make requests, placement activations,
peak transient memory, complete service-gap steps, and partial-service steps.
Every run enforces demand = served + shortfall and transient memory <= capacity.

## Limitations
This is a controlled synthetic stress test, not Alibaba production replay.
The forecast errors are stylized multiplicative biases, not empirically fitted
error distributions. Greedy placement, single-GPU replacement, and fixed
compute/memory footprints omit queueing, loading bandwidth, interference,
failures, SLOs, and heterogeneous hardware. No production savings or universal
predictive superiority is claimed.
