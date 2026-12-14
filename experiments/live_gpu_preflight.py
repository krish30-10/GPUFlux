"""Preflight checks for a real single-host NVIDIA + vLLM deployment.

This script is read-only: it does not start servers, load models, or mutate GPUs.
Run it inside the target Kaggle notebook or NVIDIA host before live serving.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def run_command(command: list[str]) -> dict:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=15, check=False
        )
        return {
            "available": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}


def main() -> int:
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": sys.platform,
        "checks": {},
    }

    nvidia_smi = shutil.which("nvidia-smi")
    report["checks"]["nvidia_smi_binary"] = {
        "available": nvidia_smi is not None,
        "path": nvidia_smi,
    }
    if nvidia_smi:
        report["checks"]["nvidia_smi_query"] = run_command([
            nvidia_smi,
            "--query-gpu=index,name,uuid,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader",
        ])
    else:
        report["checks"]["nvidia_smi_query"] = {"available": False}

    report["checks"]["torch"] = {"installed": importlib.util.find_spec("torch") is not None}
    if report["checks"]["torch"]["installed"]:
        try:
            import torch
            report["checks"]["torch"].update({
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
                "devices": [
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                    }
                    for index in range(torch.cuda.device_count())
                ],
            })
        except Exception as exc:
            report["checks"]["torch"]["error"] = repr(exc)

    report["checks"]["pynvml"] = {
        "installed": importlib.util.find_spec("pynvml") is not None
    }
    if report["checks"]["pynvml"]["installed"]:
        try:
            from gpuflux.nvml import NvmlTelemetryCollector
            with NvmlTelemetryCollector() as collector:
                report["checks"]["nvml"] = {
                    "available": True,
                    "devices": collector.snapshot_dicts(),
                }
        except Exception as exc:
            report["checks"]["nvml"] = {"available": False, "error": repr(exc)}
    else:
        report["checks"]["nvml"] = {"available": False, "error": "Install gpuflux[nvidia]"}

    report["checks"]["vllm_module"] = {
        "installed": importlib.util.find_spec("vllm") is not None
    }
    report["checks"]["vllm_cli"] = run_command(["vllm", "--version"]) if shutil.which("vllm") else {
        "available": False,
        "error": "vllm executable not found",
    }

    gpu_ok = report["checks"]["nvidia_smi_query"].get("available", False)
    nvml_ok = report["checks"]["nvml"].get("available", False)
    vllm_ok = report["checks"]["vllm_module"]["installed"] and report["checks"]["vllm_cli"].get("available", False)
    report["status"] = (
        "READY_FOR_LIVE_VLLM_TEST" if gpu_ok and nvml_ok and vllm_ok
        else "GPU_HOST_READY_VLLM_MISSING" if gpu_ok and nvml_ok
        else "GPU_HOST_NOT_READY"
    )

    output = Path("gpuflux_live_gpu_preflight.json")
    output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print(f"Saved: {output.resolve()}")
    return 0 if gpu_ok and nvml_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
