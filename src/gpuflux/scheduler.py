"""Static, reactive and residency-aware replica scheduling policies."""

from dataclasses import dataclass

from .cluster import ManagedGPUCluster


@dataclass
class SchedulerDecision:
    gpu_id: int
    requires_model_load: bool
    eviction_plan: list


class BaseScheduler:
    def __init__(self, name):
        self.name = name

    @staticmethod
    def get_eviction_plan(gpu, model_id, required_memory_gb):
        return gpu.plan_evictions(model_id, required_memory_gb)

    def choose_gpu(self, request, cluster, queue_manager, model_memory, current_time):
        raise NotImplementedError


class StaticScheduler(BaseScheduler):
    def __init__(self, model_to_gpu):
        super().__init__("Static")
        self.model_to_gpu = dict(model_to_gpu)

    def choose_gpu(self, request, cluster, queue_manager, model_memory, current_time):
        gpu_id = self.model_to_gpu.get(request.model_id)
        if gpu_id is None:
            return None
        gpu = cluster.get_gpu(gpu_id)
        if gpu.is_busy:
            return None
        plan = self.get_eviction_plan(gpu, request.model_id, model_memory[request.model_id])
        if plan is None:
            return None
        return SchedulerDecision(
            gpu_id=gpu_id,
            requires_model_load=request.model_id not in gpu.loaded_models,
            eviction_plan=plan,
        )


class ReactiveScheduler(BaseScheduler):
    def __init__(self):
        super().__init__("Reactive")

    def choose_gpu(self, request, cluster, queue_manager, model_memory, current_time):
        candidates = []
        for gpu in cluster.gpus:
            if gpu.is_busy:
                continue
            plan = self.get_eviction_plan(gpu, request.model_id, model_memory[request.model_id])
            if plan is None:
                continue
            resident = request.model_id in gpu.loaded_models
            remaining = (
                gpu.memory_available_gb
                + sum(gpu.loaded_models[m] for m in plan)
                - (0 if resident else model_memory[request.model_id])
            )
            score = (not resident, len(plan), -remaining, gpu.gpu_id)
            decision = SchedulerDecision(gpu.gpu_id, not resident, plan)
            candidates.append((score, decision))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])[1]


class GPUFluxScheduler(ReactiveScheduler):
    """Current placeholder policy; predictive features are not integrated yet."""

    def __init__(self):
        super().__init__()
        self.name = "GPUFlux"


class ResidentReplicaScheduler(BaseScheduler):
    def __init__(self, name, model_replicas):
        super().__init__(name)
        self.model_replicas = {
            model: list(gpus) for model, gpus in model_replicas.items()
        }
        self.dispatch_counts = {}

    def choose_gpu(self, request, cluster, queue_manager, model_memory, current_time):
        eligible = self.model_replicas.get(request.model_id, [])
        candidates = []
        for gpu_id in eligible:
            gpu = cluster.get_gpu(gpu_id)
            if request.model_id in gpu.loaded_models and not gpu.is_busy:
                candidates.append(gpu_id)
        if not candidates:
            return None
        selected = self.select_replica(candidates)
        self.dispatch_counts[selected] = self.dispatch_counts.get(selected, 0) + 1
        return SchedulerDecision(selected, False, [])

    def select_replica(self, candidates):
        raise NotImplementedError


class StaticReplicaScheduler(ResidentReplicaScheduler):
    def __init__(self, model_replicas):
        super().__init__("Static-Replica", model_replicas)
        self.next_replica = {}

    def select_replica(self, candidates):
        key = tuple(candidates)
        position = self.next_replica.get(key, 0)
        self.next_replica[key] = position + 1
        return candidates[position % len(candidates)]


class ReactiveReplicaScheduler(ResidentReplicaScheduler):
    def __init__(self, model_replicas):
        super().__init__("Reactive-Replica", model_replicas)

    def select_replica(self, candidates):
        return min(candidates, key=lambda gpu_id: (self.dispatch_counts.get(gpu_id, 0), gpu_id))


def create_warm_cluster(config, workloads, placement):
    """Create a cluster and load the requested model replicas at time zero."""
    cluster = ManagedGPUCluster(config)
    model_memory = {w.model_id: w.memory_requirement_gb for w in workloads}
    initial_load_count = 0

    for model_id, gpu_ids in placement.items():
        if model_id not in model_memory:
            raise ValueError(f"Unknown model: {model_id}")
        if len(gpu_ids) != len(set(gpu_ids)):
            raise ValueError(f"Duplicate GPU assignment for {model_id}")
        for gpu_id in gpu_ids:
            gpu = cluster.get_gpu(gpu_id)
            result = gpu.prepare_model(model_id, model_memory[model_id], 0.0)
            if result is None:
                raise RuntimeError(f"Cannot place {model_id} on GPU {gpu_id}")
            initial_load_count += 1
    return cluster, initial_load_count


def peek_schedulable_request(queue_manager, scheduler, cluster, model_memory, current_time):
    """Select the oldest queue head that has a currently feasible GPU."""
    candidates = sorted(
        (queue[0] for queue in queue_manager.queues.values() if queue),
        key=lambda request: (request.arrival_time, request.request_id),
    )
    for request in candidates:
        decision = scheduler.choose_gpu(
            request, cluster, queue_manager, model_memory, current_time
        )
        if decision is not None:
            return request, decision
    return None, None


def remove_queued_request(queue_manager, request):
    queue = queue_manager.queues[request.model_id]
    if not queue or queue[0].request_id != request.request_id:
        raise ValueError("Only the selected model-queue head can be removed")
    return queue.popleft()
