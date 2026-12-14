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


## Runtime reconciliation and NVIDIA telemetry

The runtime integration now has two explicit boundaries:

- `GPUFluxReconciler` translates an `OrchestrationPlan` into adapter operations.
- `NvmlTelemetryCollector` reads physical NVIDIA device metrics through NVML.

The reconciler defaults to dry-run. To apply a plan, callers must pass
`dry_run=False` and provide an implementation of the `GPUModelRuntime`
protocol. The adapter must implement GPU activation, model load/readiness,
model-level drain, unload, whole-GPU drain, deactivation, and a fresh
`GPUState` snapshot.

Reconciliation is serial and make-before-break:

1. Activate target GPUs.
2. Load missing target replicas and wait for readiness.
3. Drain and unload replicas absent from target placement.
4. Drain and deactivate GPUs no longer required.
5. Read a fresh snapshot and verify placement and active-state postconditions.

If readiness or draining fails, reconciliation stops before proceeding to
source removal. Operations already completed are not rolled back automatically;
the caller must inspect the runtime and retry or intervene. The adapter must
make model loading idempotent and must stop admitting new requests before a
drain completes.

Example dry-run:

```python
from gpuflux.reconciler import GPUFluxReconciler

result = GPUFluxReconciler().reconcile(plan, runtime)  # dry_run=True
for action in result.actions:
    print(action)
```

Applying actions is intentionally explicit:

```python
result = GPUFluxReconciler().reconcile(plan, runtime, dry_run=False)
if not result.completed:
    raise RuntimeError(result.error)
```

NVIDIA telemetry is read-only:

```bash
pip install -e ".[nvidia]"
```

```python
from gpuflux.nvml import NvmlTelemetryCollector

with NvmlTelemetryCollector() as collector:
    devices = collector.snapshot()
```

The collector reports GPU UUID/name, total/used/free VRAM, GPU utilization,
and memory utilization. NVML does not report model residency, per-model
requests, or queue depth. Those signals must come from a serving adapter;
the collector deliberately does not fabricate them.

**Hardware boundary:** this repository now contains a tested reconciliation
contract and a read-only NVML collector, not a production-ready vLLM/Kubernetes
adapter. A real serving adapter still needs to implement the runtime protocol
and be validated on an actual NVIDIA host before enabling mutations.


## Concrete serving adapter: single-host vLLM

The first concrete serving integration is `VLLMRuntimeAdapter`. It manages
one vLLM OpenAI-compatible server process per (GPU, model) replica. Each
process is bound to one physical GPU through `CUDA_VISIBLE_DEVICES` and a
unique localhost port. This is a deliberately limited first deployment target:
single host, one GPU per replica, no Kubernetes or multi-node tensor parallel.

Install vLLM in the serving environment using the
[official installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/).
The core GPUFlux package does not install vLLM automatically because its
CUDA/PyTorch build must match the host environment.

Example:

```python
from gpuflux.vllm_runtime import VLLMModelSpec, VLLMRuntimeAdapter
from gpuflux.reconciler import GPUFluxReconciler

runtime = VLLMRuntimeAdapter(
    models={
        "chat": VLLMModelSpec(
            model_id="chat", model="Qwen/Qwen2.5-3B-Instruct",
            gpu_id=0, port=8100,
        ),
        "embed": VLLMModelSpec(
            model_id="embed", model="BAAI/bge-small-en-v1.5",
            gpu_id=1, port=8101,
        ),
    },
    gpu_memory_gib={0: 24, 1: 24},
)
try:
    # Start with a dry run. The plan must target the configured model/GPU pairs.
    preview = GPUFluxReconciler().reconcile(plan, runtime, dry_run=True)
    print(preview.actions)

    # Only after checking the plan, explicitly apply it.
    applied = GPUFluxReconciler().reconcile(plan, runtime, dry_run=False)
    if not applied.completed:
        raise RuntimeError(applied.error)
finally:
    runtime.close()
```

### Request gateway contract

The HTTP gateway must wrap each forwarded request in
`runtime.request_scope(gpu_id, model_id)`. The context manager yields the
replica's base URL and tracks in-flight requests. When a drain begins, new
scopes are rejected and the drain waits for existing scopes to exit. A
production gateway must route only to replicas for which
`runtime.is_accepting(...)` is true, handle retryable admission failures,
and expose per-model arrivals/queue depth to `ModelDemandForecaster`.

The adapter polls vLLM's `/health_generate` endpoint before marking a replica
ready. It starts and terminates server processes to load/unload whole model
replicas; it does not use vLLM's development-only dynamic LoRA endpoints.
The adapter's GPU activation/deactivation is logical scheduling state only:
it does not power physical devices on or off.

### Safety and current limits

- Bind to localhost or a trusted private network. vLLM documents that its
  `--api-key` does not protect every operational endpoint; use a hardened
  reverse proxy before exposing a server beyond the host.
- The initial adapter assumes one GPU per vLLM process and a static configured
  mapping of model replicas to GPU IDs/ports. Reassigning a model to another
  GPU requires a new `VLLMModelSpec` and a controller/runtime restart in this
  first version.
- The request gateway is an integration contract, not yet a complete
  production ingress or OpenAI API proxy.
- Model loading, readiness polling, request draining, process termination,
  and final state snapshots are covered by mocked-process tests. No NVIDIA
  host has been exercised by GitHub CI; real GPU validation is still required.


## OpenAI-compatible request gateway and predictive control loop

`VLLMRequestGateway` is a standard-library WSGI application. It routes
`POST /v1/chat/completions` and `POST /v1/embeddings` (or other explicitly
configured `/v1/` paths) to the configured vLLM process, preserves upstream
status/headers, and streams response bytes to the caller. Each request remains
inside `runtime.request_scope()` for the entire response stream, so model
draining stops new admissions and waits for active responses to finish.

The gateway tracks per-model arrival counts, pending requests, in-flight
requests, rejected requests, and exposes them at `GET /_gpuflux/metrics`.
`GET /healthz` is a simple process health endpoint. The gateway uses a
bounded per-model concurrency semaphore and queue wait timeout; saturation
returns HTTP 503 with a retry hint.

Example wiring (capacity values must first be benchmarked per model/GPU):

```python
import time
from gpuflux.demand import DemandForecasterConfig, ModelDemandForecaster
from gpuflux.gateway import VLLMRequestGateway, PredictiveControlLoop
from gpuflux.orchestration import ModelProfile
from gpuflux.vllm_runtime import VLLMModelSpec, VLLMRuntimeAdapter

models = {
    "chat": VLLMModelSpec("chat", "Qwen/Qwen2.5-3B-Instruct", 0, 8100),
    "embed": VLLMModelSpec("embed", "BAAI/bge-small-en-v1.5", 1, 8101),
}
runtime = VLLMRuntimeAdapter(
    models=models,
    gpu_memory_gib={0: 24, 1: 24},
)
forecaster = ModelDemandForecaster(
    ["chat", "embed"],
    DemandForecasterConfig(
        observation_window_seconds=10,
        forecast_horizon_seconds=30,
    ),
)
gateway = VLLMRequestGateway(
    runtime=runtime,
    routes={
        "/v1/chat/completions": "chat",
        "/v1/embeddings": "embed",
    },
    forecaster=forecaster,
)
control = PredictiveControlLoop(
    gateway=gateway,
    runtime=runtime,
    models=[
        # Illustrative only: replace with measured sustainable req/s values.
        ModelProfile("chat", memory_gib=8, capacity_units_per_replica=10, min_replicas=1),
        ModelProfile("embed", memory_gib=4, capacity_units_per_replica=20, min_replicas=1),
    ],
)

try:
    # Start the gateway locally; put an authenticated reverse proxy in front
    # before allowing any other host to connect.
    with gateway.serve(host="127.0.0.1", port=8080) as server:
        import threading
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            while True:
                now = time.monotonic()
                time.sleep(10)  # one completed arrival observation window
                result = control.tick(now_s=time.monotonic(), dry_run=True)
                print(result["plan"])
                # Keep dry_run=True until the plan and capacity model are
                # reviewed on the target host. Enable mutations explicitly.
        finally:
            server.shutdown()
            server_thread.join()
finally:
    runtime.close()
```

The first operational loop is deliberately **dry-run only**. Once demand
windows and model capacity profiles have been calibrated, an operator may
explicitly call `control.tick(..., dry_run=False)` to reconcile processes.
The first version uses an EWMA of request arrivals plus a queue-backlog drain
term; it is a simple online estimator, not a learned predictor. Capacity
units must be measured in requests/second for the exact model, GPU, batch,
sequence-length, and latency target.

### Important limitations

- The gateway currently forwards configured POST paths and streams response
  bytes. It is not a full OpenAI API implementation, authentication system,
  TLS terminator, or multi-tenant ingress.
- Queue depth is the number of gateway requests waiting for a per-model
  concurrency slot; the forecaster adds this backlog to estimated arrivals.
  It is not the vLLM internal scheduler's token-level queue.
- The gateway does not yet implement health-aware multi-replica routing,
  automatic retry across replicas, request cancellation propagation, or
  distributed/multi-host control.
- The current vLLM runtime adapter has a fixed model-to-GPU mapping. The
  controller's placement plan must therefore be compatible with the configured
  adapter mapping; dynamic model relocation requires a follow-up adapter
  enhancement.
- Do not expose the development gateway or vLLM ports directly to the public
  internet. Use an authenticated reverse proxy and appropriate network policy.
- CI tests use fake runtime processes and a fake upstream HTTP connection.
  They validate routing, streaming lifecycle, demand accounting, and dry-run
  planning—not real GPU performance or physical savings.


### Multi-replica routing

For horizontal scaling, configure a unique port for every model/GPU pair:

```python
VLLMModelSpec(
    model_id="chat",
    model="Qwen/Qwen2.5-3B-Instruct",
    gpu_id=0,
    port=8100,
    ports_by_gpu={0: 8100, 1: 8102, 2: 8104},
)
```

The reconciler can then load the same model on another configured GPU. The
gateway selects among ready replicas using the lowest current active-request
count, and each request is pinned to that replica for its complete streamed
response. This is a simple least-in-flight policy, not a latency-aware router.
