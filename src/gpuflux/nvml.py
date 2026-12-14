"""Read-only NVIDIA GPU telemetry collection via NVML.

This collector reports physical device facts only. NVML cannot identify
model-to-GPU residency, per-model request counts, or queue depth; those remain
responsibilities of the serving-runtime adapter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class NvidiaDeviceTelemetry:
    gpu_id: int
    uuid: str
    name: str
    total_memory_bytes: int
    used_memory_bytes: int
    free_memory_bytes: int
    utilization_gpu_pct: int
    utilization_memory_pct: int
    captured_at_utc: str


class NvmlTelemetryCollector:
    """Collect read-only GPU inventory and utilization from NVIDIA NVML."""

    def __init__(self):
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError(
                "NVML support requires the optional dependency: "
                "pip install gpuflux[nvidia]"
            ) from exc
        self._nvml = pynvml
        self._nvml.nvmlInit()

    def close(self) -> None:
        self._nvml.nvmlShutdown()

    def snapshot(self) -> list[NvidiaDeviceTelemetry]:
        nvml = self._nvml
        captured = datetime.now(timezone.utc).isoformat()
        devices = []
        for gpu_id in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            uuid = nvml.nvmlDeviceGetUUID(handle)
            name = nvml.nvmlDeviceGetName(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode("utf-8")
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            devices.append(NvidiaDeviceTelemetry(
                gpu_id=gpu_id,
                uuid=str(uuid),
                name=str(name),
                total_memory_bytes=int(memory.total),
                used_memory_bytes=int(memory.used),
                free_memory_bytes=int(memory.free),
                utilization_gpu_pct=int(util.gpu),
                utilization_memory_pct=int(util.memory),
                captured_at_utc=captured,
            ))
        return devices

    def snapshot_dicts(self) -> list[dict]:
        return [asdict(item) for item in self.snapshot()]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False
