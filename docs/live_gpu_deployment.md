# GPUFlux live NVIDIA deployment — first hardware gate

## Goal

Move the controller from mocked runtime tests to a real NVIDIA host. The first
step is a read-only host preflight. It does not launch vLLM, download model
weights, or mutate GPU state.

## Kaggle / NVIDIA host preflight

From the repository root, after the editable install:

```bash
python -m pip install -e ".[nvidia]"
python experiments/live_gpu_preflight.py
```

The script writes `gpuflux_live_gpu_preflight.json` and reports one of:

- `READY_FOR_LIVE_VLLM_TEST`: NVIDIA driver, NVML and vLLM are visible.
- `GPU_HOST_READY_VLLM_MISSING`: physical GPU and NVML are visible, but vLLM
  still needs to be installed in a compatible serving environment.
- `GPU_HOST_NOT_READY`: the host cannot currently expose an NVIDIA GPU and
  NVML device inventory.

It records GPU model, UUID, VRAM total/free and utilization, plus PyTorch/CUDA
and vLLM availability. Share the complete JSON output before selecting a
model or attempting to load weights.

## Why preflight comes first

The vLLM/PyTorch/CUDA combination is host-specific. Installing an arbitrary
vLLM wheel into a Kaggle image can replace or conflict with its CUDA stack.
We therefore inspect the actual driver/runtime first and only then choose a
compatible vLLM installation and model size.

## Safety boundary

The preflight is read-only. The initial live serving test must bind to
localhost, use one small model, and start in dry-run mode. Do not expose the
development gateway or vLLM operational endpoints to the public internet.

## Evidence still required

A successful preflight is not a serving benchmark. The next stage must run
real requests and record request count, successful/failed requests, throughput,
time-to-first-token, end-to-end latency percentiles, queue depth, GPU
utilization, VRAM and measured GPU allocation time. Physical GPU savings can
only be claimed if the experiment actually releases/avoids allocated GPU
capacity, not merely changes the planner's logical active flag.
