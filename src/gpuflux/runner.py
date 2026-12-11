"""Discrete-event runners for warm-replica and online scale-up policies."""

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np

from .events import EventEngine
from .queues import RequestQueueManager
from .scheduler import (
    StaticReplicaScheduler,
    create_warm_cluster,
    peek_schedulable_request,
    remove_queued_request,
)


def _summarise(completed, total, makespan, allocated_gpu_seconds):
    if total <= 0 or len(completed) != total:
        raise RuntimeError("Simulation did not complete every request")
    latency = np.asarray(
        [r.completion_time - r.arrival_time for r in completed], dtype=float
    )
    queue_wait = np.asarray(
        [r.dispatch_time - r.arrival_time for r in completed], dtype=float
    )
    execution = np.asarray(
        [r.completion_time - r.start_time for r in completed], dtype=float
    )
    if not np.allclose(latency, queue_wait + execution):
        raise RuntimeError("Latency decomposition invariant failed")
    violations = sum(
        value > request.slo_seconds
        for value, request in zip(latency, completed)
    )
    return {
        "total_requests": total,
        "completed_requests": len(completed),
        "completion_rate_pct": 100.0,
        "mean_latency_sec": float(latency.mean()),
        "p50_latency_sec": float(np.percentile(latency, 50)),
        "p95_latency_sec": float(np.percentile(latency, 95)),
        "mean_queue_wait_sec": float(queue_wait.mean()),
        "p95_queue_wait_sec": float(np.percentile(queue_wait, 95)),
        "mean_execution_sec": float(execution.mean()),
        "slo_violations": int(violations),
        "slo_violation_rate_pct": 100.0 * violations / total,
        "simulation_makespan_sec": float(makespan),
        "allocated_gpu_seconds": float(allocated_gpu_seconds),
        "execution_utilisation_pct": (
            100.0 * float(execution.sum()) / allocated_gpu_seconds
        ),
    }


def run_warm_policy_simulation(
    engine, requests, config, scheduler, workloads, placement
):
    """Run a static/warm policy with all assigned replicas resident at t=0."""
    cluster, initial_load_count = create_warm_cluster(
        config, workloads, placement
    )
    model_memory = {w.model_id: w.memory_requirement_gb for w in workloads}
    queues = RequestQueueManager(model_memory)
    completed = []

    def dispatch_waiting():
        while not queues.is_empty():
            request, decision = peek_schedulable_request(
                queues, scheduler, cluster, model_memory, engine.current_time
            )
            if request is None:
                break
            gpu = cluster.get_gpu(decision.gpu_id)
            if decision.requires_model_load or decision.eviction_plan:
                raise RuntimeError("Warm policy unexpectedly requested a model load")
            request = remove_queued_request(queues, request)
            request.dispatch_time = engine.current_time
            request.assigned_gpu_id = gpu.gpu_id
            if not gpu.start_request(request.request_id, request.model_id, engine.current_time):
                raise RuntimeError("Selected GPU refused request")
            request.start_time = engine.current_time
            engine.schedule(
                engine.current_time + request.service_time_seconds,
                "request_completion",
                {"request_id": request.request_id, "gpu_id": gpu.gpu_id},
            )

    def handle(event, event_engine):
        if event.event_type == "request_arrival":
            queues.enqueue(event.payload)
            dispatch_waiting()
        elif event.event_type == "request_completion":
            request = requests[event.payload["request_id"]]
            gpu = cluster.get_gpu(event.payload["gpu_id"])
            if not gpu.complete_request(request.request_id, event_engine.current_time):
                raise RuntimeError("GPU completion state mismatch")
            request.completion_time = event_engine.current_time
            completed.append(request)
            dispatch_waiting()
        else:
            raise ValueError(f"Unexpected event type: {event.event_type}")

    event_summary = engine.run(handle)
    if not queues.is_empty():
        raise RuntimeError("Requests remain queued after the event stream")
    makespan = max(r.completion_time for r in completed)
    capacity_seconds = config.num_gpus * makespan
    metrics = _summarise(completed, len(requests), makespan, capacity_seconds)
    metrics.update({
        "scheduler": scheduler.name,
        "initial_model_load_count": initial_load_count,
        "startup_warmup_gpu_seconds": (
            initial_load_count * config.model_load_time_seconds
        ),
        "model_eviction_count": sum(g.eviction_count for g in cluster.gpus),
        "processed_events": event_summary["processed_events"],
    })
    return metrics, completed, cluster


def run_threshold_scale_up_simulation(
    engine,
    requests,
    config,
    workloads,
    initial_placement,
    additional_replicas,
    window_seconds=10,
    arrival_threshold=63,
    consecutive_windows=2,
    require_scale_up=True,
):
    """Reactive scale-up after consecutive completed high-arrival windows.

    GPU provisioning is treated as immediate. New model replicas become
    schedulable after config.model_load_time_seconds. This is a threshold
    autoscaler, not a predictive forecaster.
    """
    if window_seconds <= 0 or arrival_threshold <= 0 or consecutive_windows <= 0:
        raise ValueError("Window, threshold and streak must be positive")

    cluster, initial_load_count = create_warm_cluster(
        config, workloads, initial_placement
    )
    model_memory = {w.model_id: w.memory_requirement_gb for w in workloads}
    queues = RequestQueueManager(model_memory)
    completed = []
    scheduler = StaticReplicaScheduler(initial_placement)
    scheduler.name = "GPUFlux-Online-Threshold"

    initial_gpu_ids = {
        gpu_id for ids in initial_placement.values() for gpu_id in ids
    }
    target_gpu_ids = initial_gpu_ids | {
        gpu_id for ids in additional_replicas.values() for gpu_id in ids
    }
    if not target_gpu_ids.issubset(set(range(config.num_gpus))):
        raise ValueError("Placement references a GPU outside the configured cluster")
    if initial_gpu_ids & (target_gpu_ids - initial_gpu_ids):
        raise ValueError("Initial and additional GPU sets overlap")

    observed = {}
    state = {
        "detected": False,
        "started": False,
        "completed": False,
        "streak": 0,
        "detection_time": None,
        "detection_window": None,
        "detection_count": None,
        "ready_time": None,
        "additional_loads": 0,
    }

    def dispatch_waiting():
        while not queues.is_empty():
            request, decision = peek_schedulable_request(
                queues, scheduler, cluster, model_memory, engine.current_time
            )
            if request is None:
                break
            gpu = cluster.get_gpu(decision.gpu_id)
            if decision.requires_model_load or decision.eviction_plan:
                raise RuntimeError("Resident-replica scheduler requested loading or eviction")
            request = remove_queued_request(queues, request)
            request.dispatch_time = engine.current_time
            request.assigned_gpu_id = gpu.gpu_id
            if not gpu.start_request(request.request_id, request.model_id, engine.current_time):
                raise RuntimeError("Selected GPU refused request")
            request.start_time = engine.current_time
            engine.schedule(
                engine.current_time + request.service_time_seconds,
                "request_completion",
                {"request_id": request.request_id, "gpu_id": gpu.gpu_id},
            )

    def handle(event, event_engine):
        if event.event_type == "request_arrival":
            request = event.payload
            window_id = int(request.arrival_time // window_seconds)
            observed[window_id] = observed.get(window_id, 0) + 1
            queues.enqueue(request)
            dispatch_waiting()

        elif event.event_type == "arrival_monitor":
            closed_window = int(round(event.time / window_seconds)) - 1
            count = observed.get(closed_window, 0)
            if not state["detected"]:
                state["streak"] = state["streak"] + 1 if count >= arrival_threshold else 0
                if state["streak"] >= consecutive_windows:
                    state["detected"] = True
                    state["detection_time"] = event_engine.current_time
                    state["detection_window"] = closed_window
                    state["detection_count"] = count
                    event_engine.schedule(event_engine.current_time, "scale_up_start")

        elif event.event_type == "scale_up_start":
            if state["started"]:
                raise RuntimeError("Scale-up started more than once")
            state["started"] = True
            models_by_gpu = {}
            for model_id, gpu_ids in additional_replicas.items():
                if model_id not in model_memory:
                    raise ValueError(f"Unknown model in scale-up placement: {model_id}")
                for gpu_id in gpu_ids:
                    models_by_gpu.setdefault(gpu_id, []).append(model_id)

            for gpu_id, model_ids in models_by_gpu.items():
                gpu = cluster.get_gpu(gpu_id)
                if gpu.is_busy or gpu.loaded_models:
                    raise RuntimeError(f"GPU {gpu_id} is not empty at scale-up")
                for model_id in model_ids:
                    result = gpu.prepare_model(model_id, model_memory[model_id], event_engine.current_time)
                    if result is None or result:
                        raise RuntimeError(f"Could not load {model_id} on GPU {gpu_id}")
                    state["additional_loads"] += 1

            state["ready_time"] = event_engine.current_time + config.model_load_time_seconds
            event_engine.schedule(state["ready_time"], "scale_up_complete")

        elif event.event_type == "scale_up_complete":
            if state["completed"]:
                raise RuntimeError("Scale-up completed more than once")
            for model_id, gpu_ids in additional_replicas.items():
                for gpu_id in gpu_ids:
                    if model_id not in cluster.get_gpu(gpu_id).loaded_models:
                        raise RuntimeError(f"{model_id} missing from GPU {gpu_id}")
                    scheduler.model_replicas[model_id].append(gpu_id)
            state["completed"] = True
            dispatch_waiting()

        elif event.event_type == "request_completion":
            request = requests[event.payload["request_id"]]
            gpu = cluster.get_gpu(event.payload["gpu_id"])
            if not gpu.complete_request(request.request_id, event_engine.current_time):
                raise RuntimeError("GPU completion state mismatch")
            request.completion_time = event_engine.current_time
            completed.append(request)
            dispatch_waiting()

        else:
            raise ValueError(f"Unexpected event type: {event.event_type}")

    duration = config.duration_hours * 3600
    for boundary in range(window_seconds, duration + 1, window_seconds):
        engine.schedule(float(boundary), "arrival_monitor")

    event_summary = engine.run(handle)
    if require_scale_up and not state["detected"]:
        raise RuntimeError("Scale-up detector did not trigger")
    if state["detected"] and not state["completed"]:
        raise RuntimeError("Scale-up did not complete")
    if not queues.is_empty() or len(completed) != len(requests):
        raise RuntimeError(f"Simulation incomplete: {len(completed)} of {len(requests)} completed")

    makespan = max(r.completion_time for r in completed)
    # Added GPUs are allocated from detection, including the model-loading
    # interval. Startup model warm-up is accounted separately.
    if state["detected"]:
        pre_scale_seconds = min(state["detection_time"], makespan)
        post_scale_seconds = max(0.0, makespan - pre_scale_seconds)
        allocated_gpu_seconds = (
            len(initial_gpu_ids) * pre_scale_seconds
            + len(target_gpu_ids) * post_scale_seconds
        )
    else:
        allocated_gpu_seconds = len(initial_gpu_ids) * makespan

    metrics = _summarise(completed, len(requests), makespan, allocated_gpu_seconds)
    metrics.update({
        "scheduler": scheduler.name,
        "detection_time_sec": state["detection_time"],
        "detection_window": state["detection_window"],
        "detection_count": state["detection_count"],
        "scale_up_ready_time_sec": state["ready_time"],
        "initial_gpu_count": len(initial_gpu_ids),
        "target_gpu_count": len(target_gpu_ids) if state["detected"] else len(initial_gpu_ids),
        "initial_model_load_count": initial_load_count,
        "additional_model_load_count": state["additional_loads"],
        "total_model_load_count": initial_load_count + state["additional_loads"],
        "startup_warmup_gpu_seconds": initial_load_count * config.model_load_time_seconds,
        "model_eviction_count": sum(g.eviction_count for g in cluster.gpus),
        "processed_events": event_summary["processed_events"],
    })
    return metrics, completed, cluster, observed



def _clone_request_stream(requests):
    """Create independent mutable request objects from one common stream."""
    from .models import InferenceRequest

    source = list(requests.values()) if hasattr(requests, "values") else list(requests)
    if not source:
        raise ValueError("The shared request stream cannot be empty")

    ordered = sorted(source, key=lambda r: (r.arrival_time, r.request_id))
    ids = [request.request_id for request in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("Request IDs must be unique in the shared stream")

    clones = {}
    for request in ordered:
        if not isinstance(request, InferenceRequest):
            raise TypeError("The shared stream must contain InferenceRequest objects")
        if request.arrival_time < 0 or request.service_time_seconds <= 0:
            raise ValueError("Request arrival times must be non-negative and service times positive")
        clones[request.request_id] = replace(
            request,
            start_time=None,
            dispatch_time=None,
            completion_time=None,
            assigned_gpu_id=None,
        )
    return clones


def _stream_fingerprint(requests):
    """Stable digest of immutable request attributes shared by every policy."""
    rows = [
        [
            r.request_id,
            r.workload_id,
            r.model_id,
            float(r.arrival_time),
            float(r.service_time_seconds),
            int(r.priority),
            float(r.slo_seconds),
            r.data_source,
        ]
        for r in sorted(requests.values(), key=lambda item: (item.arrival_time, item.request_id))
    ]
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256(encoded).hexdigest()


def run_policy_comparison(
    config,
    workloads,
    requests,
    experiments=None,
    scenario_name="shared_request_stream",
    workload_seed=None,
):
    """Run named policies against identical arrivals and service-time samples.

    The request stream is generated once by the caller, then cloned into
    independent mutable request objects for each policy. Each policy gets a
    fresh event engine and cluster. Static policies are charged for their
    configured GPU count; reactive scale-up is charged from detection onward.

    Returns a dictionary containing summary rows, detailed policy runs, and
    request-stream provenance including a stable SHA-256 digest.
    """
    from .experiments import DEFAULT_EXPERIMENTS, ExperimentSpec
    from .scheduler import StaticReplicaScheduler

    selected = tuple(DEFAULT_EXPERIMENTS if experiments is None else experiments)
    if not selected:
        raise ValueError("At least one experiment specification is required")
    if any(not isinstance(item, ExperimentSpec) for item in selected):
        raise TypeError("experiments must contain ExperimentSpec objects")
    if len({item.name for item in selected}) != len(selected):
        raise ValueError("Experiment names must be unique")

    template = _clone_request_stream(requests)
    fingerprint = _stream_fingerprint(template)
    summary = []
    runs = {}

    for experiment in selected:
        max_gpu_id = max(experiment.target_gpu_ids)
        policy_config = replace(config, num_gpus=max_gpu_id + 1)
        experiment.validate_for(policy_config, workloads)

        policy_requests = _clone_request_stream(template)
        engine = EventEngine()
        for request in policy_requests.values():
            engine.schedule(request.arrival_time, "request_arrival", request)

        if experiment.policy_type == "static_replica":
            scheduler = StaticReplicaScheduler(experiment.initial_placement)
            metrics, completed, cluster = run_warm_policy_simulation(
                engine,
                policy_requests,
                policy_config,
                scheduler,
                workloads,
                experiment.initial_placement,
            )
            observed = None
            metrics.update({
                "initial_gpu_count": len(experiment.initial_gpu_ids),
                "target_gpu_count": len(experiment.initial_gpu_ids),
                "detection_time_sec": None,
                "scale_up_ready_time_sec": None,
            })
        elif experiment.policy_type == "reactive_threshold":
            metrics, completed, cluster, observed = run_threshold_scale_up_simulation(
                engine,
                policy_requests,
                policy_config,
                workloads,
                experiment.initial_placement,
                experiment.additional_replicas,
                window_seconds=experiment.window_seconds,
                arrival_threshold=experiment.arrival_threshold,
                consecutive_windows=experiment.consecutive_windows,
                require_scale_up=experiment.require_scale_up,
            )
        else:
            raise ValueError(f"Unsupported experiment policy: {experiment.policy_type}")

        startup_warmup = metrics.get("startup_warmup_gpu_seconds", 0.0)
        metrics["total_accounted_gpu_seconds"] = (
            metrics["allocated_gpu_seconds"] + startup_warmup
        )
        metrics["total_accounted_gpu_seconds_per_request"] = (
            metrics["total_accounted_gpu_seconds"] / metrics["total_requests"]
        )
        metrics.update({
            "policy_name": experiment.name,
            "policy_type": experiment.policy_type,
            "scenario_name": scenario_name,
            "workload_seed": workload_seed,
            "request_stream_sha256": fingerprint,
        })
        summary.append(dict(metrics))
        runs[experiment.name] = {
            "metrics": metrics,
            "completed": completed,
            "cluster": cluster,
            "observed_arrivals_by_window": observed,
            "requests": policy_requests,
        }

    return {
        "summary": summary,
        "runs": runs,
        "provenance": {
            "scenario_name": scenario_name,
            "workload_seed": workload_seed,
            "request_count": len(template),
            "request_stream_sha256": fingerprint,
        },
    }
