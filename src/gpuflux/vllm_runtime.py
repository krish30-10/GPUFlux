"""Single-host vLLM process adapter for GPUFlux orchestration.

Each (GPU, model) replica is a dedicated vLLM OpenAI-compatible server process.
This is intentionally a single-GPU-per-process first deployment adapter:
CUDA_VISIBLE_DEVICES selects one physical device per process. The adapter
manages process lifecycle and admission/draining; it does not power GPUs on or
off. GPU activation/deactivation is a logical scheduler state.

Keep servers bound to localhost or a trusted private network. vLLM documents
that --api-key does not authenticate every operational endpoint.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Callable, Iterator, Mapping
from urllib.error import URLError
from urllib.request import Request, urlopen

from .orchestration import GPUState


@dataclass(frozen=True)
class VLLMModelSpec:
    model_id: str
    model: str
    gpu_id: int
    port: int
    served_model_name: str | None = None
    extra_args: tuple[str, ...] = ()
    ports_by_gpu: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        if not self.model_id or not self.model:
            raise ValueError("model_id and model are required")
        if self.gpu_id < 0 or not 1 <= self.port <= 65535:
            raise ValueError("gpu_id or port is invalid")
        if any(arg in {"--model", "--port", "--served-model-name"} for arg in self.extra_args):
            raise ValueError("model, port and served-model-name are controlled by GPUFlux")
        if self.ports_by_gpu is not None:
            if self.gpu_id not in self.ports_by_gpu or self.ports_by_gpu[self.gpu_id] != self.port:
                raise ValueError("ports_by_gpu must include the default gpu_id/port pair")
            if any(gpu < 0 or not 1 <= port <= 65535 for gpu, port in self.ports_by_gpu.items()):
                raise ValueError("ports_by_gpu contains an invalid GPU ID or port")

    def port_for_gpu(self, gpu_id: int) -> int:
        if self.ports_by_gpu is None:
            if gpu_id != self.gpu_id:
                raise ValueError(f"model {self.model_id} has no replica port configured for GPU {gpu_id}")
            return self.port
        try:
            return int(self.ports_by_gpu[gpu_id])
        except KeyError as exc:
            raise ValueError(f"model {self.model_id} has no replica port configured for GPU {gpu_id}") from exc


@dataclass
class _Replica:
    spec: VLLMModelSpec
    process: subprocess.Popen
    accepting: bool = True
    in_flight: int = 0
    ready: bool = False


class VLLMRuntimeAdapter:
    """Implements GPUModelRuntime using one vLLM server process per replica.

    The serving gateway must wrap each forwarded request in request_scope().
    Once drain_model() begins, new scopes are rejected and existing requests
    are allowed to finish before the process is terminated.

    This adapter is intended for a trusted, single-host deployment. It does
    not configure a public ingress, authentication proxy, or GPU power state.
    """

    def __init__(
        self,
        *,
        models: Mapping[str, VLLMModelSpec],
        gpu_memory_gib: Mapping[int, float],
        host: str = "127.0.0.1",
        api_key: str | None = None,
        startup_timeout_s: float = 300.0,
        process_factory: Callable = subprocess.Popen,
        http_get: Callable | None = None,
        terminate_timeout_s: float = 30.0,
        vllm_executable: str = "vllm",
        health_path: str = "/health",
    ) -> None:
        if not models or not gpu_memory_gib:
            raise ValueError("models and GPU inventory are required")
        if startup_timeout_s <= 0 or terminate_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        if not vllm_executable:
            raise ValueError("vllm_executable is required")
        if not health_path.startswith("/") or "?" in health_path:
            raise ValueError("health_path must be an absolute URL path")
        if any(key != spec.model_id for key, spec in models.items()):
            raise ValueError("model mapping keys must match model_id")
        if any(spec.gpu_id not in gpu_memory_gib for spec in models.values()):
            raise ValueError("every model GPU must exist in gpu_memory_gib")
        ports = [port for spec in models.values() for port in (spec.ports_by_gpu.values() if spec.ports_by_gpu is not None else [spec.port])]
        if len(ports) != len(set(ports)):
            raise ValueError("each configured model/GPU replica must use a unique host port")
        if any(memory <= 0 for memory in gpu_memory_gib.values()):
            raise ValueError("GPU memory capacities must be positive")

        self.models = dict(models)
        self.gpu_memory_gib = {int(k): float(v) for k, v in gpu_memory_gib.items()}
        self.host = host
        self.api_key = api_key
        self.startup_timeout_s = float(startup_timeout_s)
        self.terminate_timeout_s = float(terminate_timeout_s)
        self.vllm_executable = vllm_executable
        self.health_path = health_path
        self._process_factory = process_factory
        self._http_get = http_get or self._default_http_get
        self._replicas: dict[tuple[int, str], _Replica] = {}
        self._active_gpus = set(self.gpu_memory_gib)
        self._condition = threading.Condition(threading.RLock())

    def _default_http_get(self, url: str, timeout: float) -> int:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(url, headers=headers, method="GET")
        with urlopen(request, timeout=timeout) as response:
            return int(response.status)

    def _key(self, gpu_id: int, model_id: str) -> tuple[int, str]:
        if gpu_id not in self.gpu_memory_gib:
            raise ValueError(f"unknown GPU {gpu_id}")
        if model_id not in self.models:
            raise ValueError(f"unknown model {model_id}")
        self.models[model_id].port_for_gpu(gpu_id)
        return gpu_id, model_id

    def _base_url(self, spec: VLLMModelSpec) -> str:
        return f"http://{self.host}:{spec.port}"

    def snapshot(self) -> list[GPUState]:
        with self._condition:
            result = []
            for gpu_id, memory in sorted(self.gpu_memory_gib.items()):
                replicas = [
                    replica for (device, _), replica in self._replicas.items()
                    if device == gpu_id
                ]
                result.append(GPUState(
                    gpu_id=gpu_id,
                    memory_capacity_gib=memory,
                    active=gpu_id in self._active_gpus,
                    loaded_models=tuple(sorted(replica.spec.model_id for replica in replicas)),
                    active_requests=sum(replica.in_flight for replica in replicas),
                ))
            return result

    def activate_gpu(self, gpu_id: int) -> None:
        if gpu_id not in self.gpu_memory_gib:
            raise ValueError(f"unknown GPU {gpu_id}")
        with self._condition:
            self._active_gpus.add(gpu_id)

    def load_model(self, gpu_id: int, model_id: str) -> None:
        key = self._key(gpu_id, model_id)
        with self._condition:
            if key in self._replicas:
                return
            if gpu_id not in self._active_gpus:
                raise RuntimeError(f"GPU {gpu_id} is not logically active")
            configured = self.models[model_id]
            spec = replace(configured, gpu_id=gpu_id, port=configured.port_for_gpu(gpu_id))
            command = [
                self.vllm_executable, "serve", spec.model,
                "--host", self.host,
                "--port", str(spec.port),
                "--served-model-name", spec.served_model_name or model_id,
                "--tensor-parallel-size", "1",
                *spec.extra_args,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            if self.api_key:
                env["VLLM_API_KEY"] = self.api_key
            process = self._process_factory(
                command,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._replicas[key] = _Replica(spec=spec, process=process)

    def wait_model_ready(self, gpu_id: int, model_id: str, timeout_s: float) -> bool:
        key = self._key(gpu_id, model_id)
        deadline = time.monotonic() + min(float(timeout_s), self.startup_timeout_s)
        with self._condition:
            replica = self._replicas.get(key)
            if replica is None:
                return False
        url = self._base_url(replica.spec) + self.health_path
        while time.monotonic() < deadline:
            if replica.process.poll() is not None:
                return False
            try:
                if self._http_get(url, min(2.0, max(0.1, deadline - time.monotonic()))) == 200:
                    with self._condition:
                        current = self._replicas.get(key)
                        if current is replica:
                            current.ready = True
                    return True
            except (OSError, URLError, TimeoutError):
                pass
            time.sleep(0.25)
        return False

    @contextmanager
    def request_scope(self, gpu_id: int, model_id: str) -> Iterator[str]:
        """Admission token for a gateway forwarding one request to vLLM."""
        key = self._key(gpu_id, model_id)
        with self._condition:
            replica = self._replicas.get(key)
            if replica is None or not replica.ready or not replica.accepting:
                raise RuntimeError(f"model {model_id} on GPU {gpu_id} is not accepting requests")
            replica.in_flight += 1
        try:
            yield self._base_url(replica.spec)
        finally:
            with self._condition:
                replica.in_flight -= 1
                self._condition.notify_all()

    def is_accepting(self, gpu_id: int, model_id: str) -> bool:
        key = self._key(gpu_id, model_id)
        with self._condition:
            replica = self._replicas.get(key)
            return bool(replica and replica.ready and replica.accepting)

    def drain_model(self, gpu_id: int, model_id: str, timeout_s: float) -> bool:
        key = self._key(gpu_id, model_id)
        deadline = time.monotonic() + timeout_s
        with self._condition:
            replica = self._replicas.get(key)
            if replica is None:
                return True
            replica.accepting = False
            while replica.in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    replica.accepting = True
                    return False
                self._condition.wait(remaining)
            return True

    def unload_model(self, gpu_id: int, model_id: str) -> None:
        key = self._key(gpu_id, model_id)
        with self._condition:
            replica = self._replicas.get(key)
            if replica is None:
                return
            if replica.in_flight:
                raise RuntimeError("cannot unload a replica with in-flight requests")
            if replica.accepting:
                raise RuntimeError("replica must be drained before unloading")
            del self._replicas[key]
        if replica.process.poll() is None:
            replica.process.terminate()
            try:
                replica.process.wait(timeout=self.terminate_timeout_s)
            except subprocess.TimeoutExpired:
                replica.process.kill()
                replica.process.wait(timeout=self.terminate_timeout_s)

    def drain_gpu(self, gpu_id: int, timeout_s: float) -> bool:
        if gpu_id not in self.gpu_memory_gib:
            raise ValueError(f"unknown GPU {gpu_id}")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            replicas = [
                replica for (device, _), replica in self._replicas.items()
                if device == gpu_id
            ]
            for replica in replicas:
                replica.accepting = False
            while any(replica.in_flight for replica in replicas):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for replica in replicas:
                        replica.accepting = True
                    return False
                self._condition.wait(remaining)
            return True

    def deactivate_gpu(self, gpu_id: int) -> None:
        if gpu_id not in self.gpu_memory_gib:
            raise ValueError(f"unknown GPU {gpu_id}")
        with self._condition:
            if any(device == gpu_id for device, _ in self._replicas):
                raise RuntimeError("cannot deactivate a GPU with loaded model processes")
            self._active_gpus.discard(gpu_id)

    def close(self) -> None:
        """Best-effort orderly shutdown of every managed vLLM process."""
        with self._condition:
            keys = list(self._replicas)
            for replica in self._replicas.values():
                replica.accepting = False
        for gpu_id, model_id in keys:
            self.drain_model(gpu_id, model_id, self.terminate_timeout_s)
            self.unload_model(gpu_id, model_id)

    def __enter__(self) -> "VLLMRuntimeAdapter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False
