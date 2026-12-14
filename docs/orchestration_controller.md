# GPUFlux orchestration controller — first integration milestone

## Status

**Implemented in this branch:** a side-effect-free predictive orchestration planner with model-level demand forecasts, memory-aware replica placement, active-request pinning, scale-up/down recommendations, migration suggestions, and explicit unmet-demand warnings.

**Not implemented yet:** hardware provisioning, model loading/unloading, live metrics collection, online forecast generation from per-model QPS, migration execution, Kubernetes/NVIDIA integration, and live vLLM serving. The CI test job installs the `analysis` extra because the existing forecast tests import scikit-learn.

## Decision flow

1. Receive a timestamped demand forecast for every configured model.
2. Reject forecasts issued after the controller decision time or forecasts with inconsistent target times.
3. Convert forecast demand into replica counts using per-replica capacity and a configurable target utilization.
4. Preserve replicas on GPUs with active requests.
5. Retain useful existing replicas and place missing replicas with a best-fit memory policy, preferring already-active GPUs.
6. Recommend GPU scale-up for newly required devices and scale-down only for idle devices with no target replicas.
7. Pair removed idle replicas with new placements as migration suggestions.
8. Report capacity shortfall and any safety warnings rather than silently claiming the plan is feasible.

## API

The public entry point is:

```python
from gpuflux.orchestration import (
    GPUFluxOrchestrator, GPUState, ModelProfile,
    ModelDemandForecast, OrchestrationConfig,
)

controller = GPUFluxOrchestrator(OrchestrationConfig(target_utilization=0.70))
plan = controller.plan(
    now_s=100.0,
    models=[
        ModelProfile("chat", memory_gib=20, capacity_units_per_replica=10),
        ModelProfile("embed", memory_gib=10, capacity_units_per_replica=20),
    ],
    forecasts=[
        ModelDemandForecast("chat", 14, issued_at_s=90, target_at_s=120),
        ModelDemandForecast("embed", 15, issued_at_s=90, target_at_s=120),
    ],
    gpus=[
        GPUState(0, 40, active=True, loaded_models=("chat",)),
        GPUState(1, 40, active=True, loaded_models=("embed",)),
        GPUState(2, 40, active=False),
    ],
)
```

The planner returns target placement, desired active GPU IDs, scale-up and scale-down candidates, migration suggestions, replica counts, estimated capacity, unmet demand, and warnings. It does not mutate the supplied inventory.

## Important semantics

- `demand_units` and `capacity_units_per_replica` must use the same application-defined capacity unit. They are not inferred automatically from SM utilization.
- Forecast timestamps are validated. A forecast must be issued no later than `now_s` and target a common future time.
- One replica of a given model is allowed per GPU in this first planner.
- GPU memory is a hard placement constraint.
- Any GPU with active requests is pinned; its loaded replicas are not removed and it is never recommended for scale-down.
- A replica migration is a recommendation only. A runtime adapter must implement safe make-before-break or break-before-make behavior and verify readiness before switching traffic.
- Scale-down is a recommendation only. An adapter must drain a GPU before releasing it.
- This is a controller planning component, not yet a live GPU orchestrator or evidence of physical GPU savings.

## Next integration work

1. Adapt measured per-model QPS/queue signals into calibrated `ModelDemandForecast` values.
2. Connect planner decisions to the existing request scheduler and model residency manager.
3. Add a reconciliation loop that applies one safe action at a time and verifies actual device state.
4. Add NVIDIA telemetry and a hardware adapter.
5. Add vLLM serving integration and compare static, reactive, and predictive policies on identical request streams.


## Per-model demand input adapter

The next integration step now includes a small online estimator in
`gpuflux.demand.ModelDemandForecaster`. The serving layer supplies the number
of arrivals and current queued requests for each model at the end of each
fixed observation window:

```python
from gpuflux.demand import ModelDemandForecaster

forecaster = ModelDemandForecaster(["chat", "embed"])
forecasts = forecaster.observe(
    timestamp_s=120.0,
    arrivals_by_model={"chat": 24, "embed": 8},
    queued_by_model={"chat": 12, "embed": 0},
)
```

The estimator applies an EWMA to observed arrival rate and adds a backlog
drain term (queued requests divided by forecast horizon). Its output unit is
requests/second. Consequently, each `ModelProfile.capacity_units_per_replica`
must be calibrated as sustainable requests/second for that model on the
target GPU class. The estimator does not derive this capacity from SM
utilization or telemetry.

The estimator is intentionally separate from the existing Alibaba telemetry
replay: that source contains aggregate GPU telemetry and does not provide
per-model request arrivals or queue depths. Those signals must come from the
serving/request layer before the forecasts can represent live demand.
