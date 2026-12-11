"""GPU device and cluster state with transactional LRU model eviction."""

from typing import Dict


class ManagedGPUDevice:
    def __init__(self, gpu_id: int, memory_capacity_gb: float):
        if memory_capacity_gb <= 0:
            raise ValueError("GPU memory capacity must be positive")
        self.gpu_id = int(gpu_id)
        self.memory_capacity_gb = float(memory_capacity_gb)
        self.loaded_models: Dict[str, float] = {}
        self.model_last_used: Dict[str, float] = {}
        self.active_request_id = None
        self.active_model_id = None
        self.eviction_count = 0

    @property
    def memory_used_gb(self):
        return sum(self.loaded_models.values())

    @property
    def memory_available_gb(self):
        return self.memory_capacity_gb - self.memory_used_gb

    @property
    def is_busy(self):
        return self.active_request_id is not None

    def touch_model(self, model_id, current_time):
        if model_id in self.loaded_models:
            self.model_last_used[model_id] = float(current_time)

    def plan_evictions(self, model_id, required_memory_gb):
        """Return an LRU eviction plan without mutating state, or None."""
        required_memory_gb = float(required_memory_gb)
        if required_memory_gb <= 0:
            raise ValueError("Model memory must be positive")
        if required_memory_gb > self.memory_capacity_gb:
            return None
        if model_id in self.loaded_models:
            return []

        required_extra = required_memory_gb - self.memory_available_gb
        if required_extra <= 0:
            return []

        candidates = [
            model for model in self.loaded_models
            if model != self.active_model_id
        ]
        candidates.sort(
            key=lambda model: (self.model_last_used.get(model, 0.0), model)
        )

        plan, freed = [], 0.0
        for victim in candidates:
            plan.append(victim)
            freed += self.loaded_models[victim]
            if freed >= required_extra:
                return plan
        return None

    def prepare_model(self, model_id, required_memory_gb, current_time):
        required_memory_gb = float(required_memory_gb)
        if required_memory_gb <= 0:
            raise ValueError("Model memory must be positive")
        if model_id in self.loaded_models:
            self.touch_model(model_id, current_time)
            return []

        plan = self.plan_evictions(model_id, required_memory_gb)
        if plan is None:
            return None

        # Commit only after a complete feasible plan has been found.
        for victim in plan:
            del self.loaded_models[victim]
            del self.model_last_used[victim]
            self.eviction_count += 1

        self.loaded_models[model_id] = required_memory_gb
        self.model_last_used[model_id] = float(current_time)
        return plan

    def start_request(self, request_id, model_id, current_time):
        if self.is_busy or model_id not in self.loaded_models:
            return False
        self.active_request_id = request_id
        self.active_model_id = model_id
        self.touch_model(model_id, current_time)
        return True

    def complete_request(self, request_id, current_time):
        if self.active_request_id != request_id:
            return False
        completed_model = self.active_model_id
        self.active_request_id = None
        self.active_model_id = None
        self.touch_model(completed_model, current_time)
        return True

    def snapshot(self):
        return {
            "gpu_id": self.gpu_id,
            "memory_capacity_gb": self.memory_capacity_gb,
            "memory_used_gb": self.memory_used_gb,
            "memory_available_gb": self.memory_available_gb,
            "loaded_models": list(self.loaded_models),
            "active_model_id": self.active_model_id,
            "active_request_id": self.active_request_id,
            "eviction_count": self.eviction_count,
        }


class ManagedGPUCluster:
    def __init__(self, config):
        self.gpus = [
            ManagedGPUDevice(i, config.gpu_memory_capacity_gb)
            for i in range(config.num_gpus)
        ]

    def get_gpu(self, gpu_id):
        if not isinstance(gpu_id, int) or gpu_id < 0 or gpu_id >= len(self.gpus):
            raise ValueError(f"Invalid GPU ID: {gpu_id}")
        return self.gpus[gpu_id]

    def snapshot(self):
        return [gpu.snapshot() for gpu in self.gpus]
