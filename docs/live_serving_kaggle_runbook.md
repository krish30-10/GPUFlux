# Live Serving and Predictive Control — Kaggle Runbook

This runbook connects the existing GPUFlux planner, request gateway, reconciler,
and vLLM process adapter to a two-T4 Kaggle runtime.

## Evidence and safety boundaries

- The initial single-T4 capacity estimate below (1.95 requests/s) is a provisional
  measurement from the Qwen2.5-1.5B benchmark: 24 requests at concurrency 4.
  Recalibrate it with longer repeated runs before making performance claims.
- The planner's demand input is an online EWMA of observed request arrivals plus
  queue pressure. It is a short-horizon online estimate, not the seasonal/ridge
  Alibaba trace forecasting model.
- GPUFlux can start and stop vLLM processes and release GPU memory. On Kaggle it
  cannot power off or deallocate the physical T4 device; logical GPU scale-down
  is not a cloud billing or physical-GPU-savings claim.
- Start with dry-run plans. Apply only after inspecting the target placement.
- Bind the gateway to localhost. This prototype does not provide client auth.

## 1. Update the Kaggle checkout

From the existing repository directory:

```bash
cd /kaggle/working/GPUFlux
git fetch origin
git checkout -B research/live-predictive-control origin/research/live-predictive-control
pip install -e ".[nvidia,test]"
```

The vLLM executable is deliberately configured separately because vLLM lives in
the isolated environment created earlier.

## 2. Stop the manually started vLLM servers

Only do this after confirming no benchmark request is in progress. The current
notebook variables are `server` (port 8000) and `server_gpu1` (port 8001):

```python
for process in (server, server_gpu1):
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=30)
```

If either variable does not exist, inspect `ps -ef` and stop only the known
vLLM processes. Do not kill the Jupyter kernel.

## 3. Configure GPUFlux-managed runtime

```python
import time
import threading
import requests

from gpuflux import (
    DemandForecasterConfig,
    ModelDemandForecaster,
    ModelProfile,
    OrchestrationConfig,
    GPUFluxOrchestrator,
    GPUFluxReconciler,
    VLLMModelSpec,
    VLLMRuntimeAdapter,
    VLLMRequestGateway,
    PredictiveControlLoop,
)

MODEL_ID = "chat"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
VLLM_BIN = "/kaggle/working/vllm-env/bin/vllm"

runtime = VLLMRuntimeAdapter(
    models={
        MODEL_ID: VLLMModelSpec(
            model_id=MODEL_ID,
            model=MODEL_NAME,
            gpu_id=0,
            port=8000,
            served_model_name=MODEL_ID,
            ports_by_gpu={0: 8000, 1: 8001},
            extra_args=(
                "--max-model-len", "2048",
                "--gpu-memory-utilization", "0.75",
            ),
        )
    },
    gpu_memory_gib={0: 15.0, 1: 15.0},
    vllm_executable=VLLM_BIN,
    health_path="/health",
    startup_timeout_s=300,
)

forecaster = ModelDemandForecaster(
    [MODEL_ID],
    DemandForecasterConfig(
        observation_window_seconds=15,
        forecast_horizon_seconds=30,
        ewma_alpha=0.35,
    ),
)

gateway = VLLMRequestGateway(
    runtime=runtime,
    routes={"/v1/chat/completions": MODEL_ID},
    forecaster=forecaster,
    max_concurrent_requests_per_model=4,
    max_queued_requests_per_model=32,
    queue_wait_timeout_s=30,
)

controller = PredictiveControlLoop(
    gateway=gateway,
    runtime=runtime,
    models=[
        ModelProfile(
            model_id=MODEL_ID,
            memory_gib=11.5,
            capacity_units_per_replica=1.95,
            min_replicas=1,
            max_replicas=2,
        )
    ],
    orchestrator=GPUFluxOrchestrator(
        OrchestrationConfig(
            target_utilization=0.70,
            min_active_gpus=1,
            max_active_gpus=2,
            allow_scale_down=True,
        )
    ),
    reconciler=GPUFluxReconciler(
        drain_timeout_s=120,
        ready_timeout_s=300,
    ),
)
print("GPUFlux runtime and controller configured.")
```

The 11.5-GiB model footprint and 1.95 requests/s replica capacity are starting
estimates from the current single-GPU run, not universal model constants.

## 4. Preview and apply the initial one-replica plan

```python
now = time.monotonic()
preview = controller.tick(now_s=now, dry_run=True)
print("Forecasts:", preview["forecasts"])
print("Target placement:", preview["plan"].target_placement)
print("Scale up:", preview["plan"].scale_up_gpu_ids)
print("Scale down:", preview["plan"].scale_down_gpu_ids)
print("Warnings:", preview["plan"].warnings)
print("Actions:", preview["reconciliation"].actions)
```

Inspect the output. For the configured minimum of one replica, the expected
initial placement is one replica on GPU 0 and no replica on GPU 1. If the plan
looks correct, apply that exact plan (do not call `controller.tick` again yet):

```python
applied = controller.reconciler.reconcile(
    preview["plan"], runtime, dry_run=False
)
print(applied)
assert applied.completed, applied.error
```

The adapter launches vLLM on the selected GPU and waits for `/health` before
marking the replica ready.

## 5. Start the threaded GPUFlux gateway

```python
gateway_server = gateway.serve(host="127.0.0.1", port=8080)
gateway_thread = threading.Thread(
    target=gateway_server.serve_forever,
    daemon=True,
)
gateway_thread.start()

health = requests.get("http://127.0.0.1:8080/healthz", timeout=5)
print(health.status_code, health.text)
```

Send inference through GPUFlux (not directly to vLLM). The served model name is
`chat`:

```python
payload = {
    "model": "chat",
    "messages": [{"role": "user", "content": "Explain predictive GPU orchestration."}],
    "max_tokens": 100,
    "temperature": 0,
}
response = requests.post(
    "http://127.0.0.1:8080/v1/chat/completions",
    json=payload,
    timeout=180,
)
print(response.status_code, response.json()["choices"][0]["message"]["content"])
```

## 6. Observe a load window, preview scale-up, then apply

Drive a repeatable burst of requests through the gateway. Keep the request count
and concurrency the same for comparisons:

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def gateway_request(i):
    body = {
        "model": "chat",
        "messages": [{"role": "user", "content": f"Explain GPU scheduling. Request {i}"}],
        "max_tokens": 128,
        "temperature": 0,
    }
    r = requests.post(
        "http://127.0.0.1:8080/v1/chat/completions",
        json=body,
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["usage"]

started = time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(gateway_request, i) for i in range(24)]
    usage = [future.result() for future in as_completed(futures)]
elapsed = time.perf_counter() - started
print("Requests:", len(usage), "elapsed_s:", round(elapsed, 2))
print("Gateway metrics:", requests.get(
    "http://127.0.0.1:8080/_gpuflux/metrics", timeout=5
).json())
```

Wait until the 15-second observation window has elapsed since the previous
controller tick, then preview the next plan:

```python
time.sleep(max(0, 15 - elapsed))
scale_preview = controller.tick(now_s=time.monotonic(), dry_run=True)
print("Forecasts:", scale_preview["forecasts"])
print("Target placement:", scale_preview["plan"].target_placement)
print("Scale up:", scale_preview["plan"].scale_up_gpu_ids)
print("Scale down:", scale_preview["plan"].scale_down_gpu_ids)
print("Warnings:", scale_preview["plan"].warnings)
```

Only if the plan requests GPU 1 and the forecast/placement is sensible, apply it:

```python
scale_result = controller.reconciler.reconcile(
    scale_preview["plan"], runtime, dry_run=False
)
print(scale_result)
assert scale_result.completed, scale_result.error
```

The second vLLM replica is started by GPUFlux and readiness-checked before
requests can be routed to it.

## 7. Verify runtime state and telemetry

```python
from gpuflux import NvmlTelemetryCollector

print("Runtime:", runtime.snapshot())
print("Gateway:", gateway.metrics())
with NvmlTelemetryCollector() as collector:
    for device in collector.snapshot_dicts():
        print(device)
```

## 8. Test scale-down after a quiet window

After the burst completes, allow a full quiet observation window to pass with
no requests. Preview the next controller tick:

```python
time.sleep(15)
quiet_preview = controller.tick(now_s=time.monotonic(), dry_run=True)
print("Forecasts:", quiet_preview["forecasts"])
print("Target placement:", quiet_preview["plan"].target_placement)
print("Scale down:", quiet_preview["plan"].scale_down_gpu_ids)
print("Warnings:", quiet_preview["plan"].warnings)
```

If GPU 1 is idle, has no in-flight requests, and is listed for scale-down,
apply the plan. The reconciler drains requests, unloads the replica, and marks
the GPU logically inactive. The physical Kaggle T4 remains allocated.

## Cleanup

```python
gateway_server.shutdown()
gateway_server.server_close()
runtime.close()
```

Record each experiment's configuration, request count, concurrency, response
tokens, elapsed time, latency percentiles, GPU telemetry, scale actions, and
failed requests. Repeat each configuration several times. Compare against the
always-on two-replica baseline; do not infer GPU savings from one short run.
