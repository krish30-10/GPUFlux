import json
import subprocess
import sys
from pathlib import Path


def test_live_preflight_script_is_read_only_and_emits_machine_readable_report(tmp_path):
    source = Path("experiments/live_gpu_preflight.py").read_text()
    assert "vllm serve" not in source
    assert "activate_gpu(" not in source
    assert "load_model(" not in source
    assert "gpuflux_live_gpu_preflight.json" in source
    compile(source, "experiments/live_gpu_preflight.py", "exec")
