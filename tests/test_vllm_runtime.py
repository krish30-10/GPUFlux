import threading
import time

import pytest

from gpuflux.vllm_runtime import VLLMModelSpec, VLLMRuntimeAdapter


class FakeProcess:
    def __init__(self, command, **kwargs):
        self.command = command
        self.kwargs = kwargs
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def make_runtime(http_get=None):
    processes = []

    def factory(command, **kwargs):
        process = FakeProcess(command, **kwargs)
        processes.append(process)
        return process

    runtime = VLLMRuntimeAdapter(
        models={
            "chat": VLLMModelSpec("chat", "org/chat-model", 0, 8100),
            "embed": VLLMModelSpec("embed", "org/embed-model", 1, 8101),
        },
        gpu_memory_gib={0: 24, 1: 24},
        process_factory=factory,
        http_get=http_get or (lambda url, timeout: 200),
        startup_timeout_s=0.2,
    )
    return runtime, processes


def test_load_starts_one_process_bound_to_selected_gpu_and_waits_for_readiness():
    runtime, processes = make_runtime()
    runtime.load_model(1, "embed")
    assert len(processes) == 1
    assert processes[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert "--served-model-name" in processes[0].command
    assert runtime.wait_model_ready(1, "embed", 0.1)
    state = {gpu.gpu_id: gpu for gpu in runtime.snapshot()}
    assert state[1].loaded_models == ("embed",)
    assert runtime.is_accepting(1, "embed")
    runtime.close()


def test_request_scope_blocks_admission_while_draining_and_waits_for_inflight():
    runtime, _ = make_runtime()
    runtime.load_model(0, "chat")
    assert runtime.wait_model_ready(0, "chat", 0.1)
    entered = threading.Event()
    release = threading.Event()

    def request():
        with runtime.request_scope(0, "chat"):
            entered.set()
            release.wait(1)

    worker = threading.Thread(target=request)
    worker.start()
    assert entered.wait(1)
    result = []
    drainer = threading.Thread(target=lambda: result.append(runtime.drain_model(0, "chat", 1)))
    drainer.start()
    time.sleep(0.05)
    assert not runtime.is_accepting(0, "chat")
    with pytest.raises(RuntimeError, match="not accepting"):
        with runtime.request_scope(0, "chat"):
            pass
    release.set()
    worker.join(1)
    drainer.join(1)
    assert result == [True]
    runtime.unload_model(0, "chat")
    assert runtime.snapshot()[0].loaded_models == ()


def test_drain_timeout_reopens_admission_and_preserves_process():
    runtime, processes = make_runtime()
    runtime.load_model(0, "chat")
    runtime.wait_model_ready(0, "chat", 0.1)
    entered = threading.Event()
    release = threading.Event()

    def request():
        with runtime.request_scope(0, "chat"):
            entered.set()
            release.wait(1)

    worker = threading.Thread(target=request)
    worker.start()
    assert entered.wait(1)
    assert runtime.drain_model(0, "chat", 0.01) is False
    assert runtime.is_accepting(0, "chat")
    assert not processes[0].terminated
    release.set()
    worker.join(1)
    runtime.close()


def test_deactivation_refuses_loaded_replica():
    runtime, _ = make_runtime()
    runtime.load_model(0, "chat")
    with pytest.raises(RuntimeError, match="loaded"):
        runtime.deactivate_gpu(0)
    runtime.close()


def test_model_can_be_loaded_as_replica_on_another_configured_gpu():
    processes = []
    def factory(command, **kwargs):
        process = FakeProcess(command, **kwargs)
        processes.append(process)
        return process

    runtime = VLLMRuntimeAdapter(
        models={
            "chat": VLLMModelSpec(
                "chat", "org/chat-model", 0, 8100,
                ports_by_gpu={0: 8100, 1: 8102},
            ),
        },
        gpu_memory_gib={0: 24, 1: 24},
        process_factory=factory,
        http_get=lambda url, timeout: 200,
    )
    runtime.load_model(1, "chat")
    assert processes[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert "--port" in processes[0].command
    assert processes[0].command[processes[0].command.index("--port") + 1] == "8102"
    assert runtime.wait_model_ready(1, "chat", 0.1)
    assert runtime.snapshot()[1].loaded_models == ("chat",)
    runtime.close()


def test_runtime_uses_configured_vllm_executable_and_health_path():
    processes = []
    checked_urls = []

    def factory(command, **kwargs):
        process = FakeProcess(command, **kwargs)
        processes.append(process)
        return process

    def http_get(url, timeout):
        checked_urls.append(url)
        return 200

    runtime = VLLMRuntimeAdapter(
        models={
            "chat": VLLMModelSpec("chat", "org/chat-model", 0, 8100),
        },
        gpu_memory_gib={0: 15},
        process_factory=factory,
        http_get=http_get,
        vllm_executable="/opt/vllm-env/bin/vllm",
        health_path="/health",
    )

    runtime.load_model(0, "chat")
    assert processes[0].command[0] == "/opt/vllm-env/bin/vllm"
    assert runtime.wait_model_ready(0, "chat", 0.1)
    assert checked_urls == ["http://127.0.0.1:8100/health"]
    runtime.close()
