"""Reproducible synthetic workload and burst generation."""

import random
from dataclasses import replace

from .events import EventEngine
from .models import InferenceRequest


def scale_workloads_to_utilization(workloads, target_utilization, reference_gpu_count):
    if target_utilization <= 0:
        raise ValueError("target_utilization must be positive")
    if reference_gpu_count <= 0:
        raise ValueError("reference_gpu_count must be positive")
    base_demand = sum(
        w.base_arrival_rate * w.service_time_seconds / 60.0
        for w in workloads
    )
    if base_demand <= 0:
        raise ValueError("Base workload demand must be positive")
    factor = reference_gpu_count * target_utilization / base_demand
    return [
        replace(w, base_arrival_rate=w.base_arrival_rate * factor)
        for w in workloads
    ], factor


def _generate_segmented_requests(config, workloads, segments, seed):
    """Generate Poisson arrivals and exponential service times by segment."""
    rng = random.Random(seed)
    engine = EventEngine()
    requests = {}
    counter = 0
    by_id = {w.workload_id: w for w in workloads}

    for workload_id, workload_segments in segments.items():
        workload = by_id[workload_id]
        for start, end, rate_per_minute in workload_segments:
            if end <= start or rate_per_minute <= 0:
                continue
            rate_per_second = rate_per_minute / 60.0
            current = float(start)
            while True:
                current += rng.expovariate(rate_per_second)
                if current >= end:
                    break
                counter += 1
                request_id = f"REQ_{counter:07d}"
                service = rng.expovariate(1.0 / workload.service_time_seconds)
                request = InferenceRequest(
                    request_id=request_id,
                    workload_id=workload.workload_id,
                    model_id=workload.model_id,
                    arrival_time=current,
                    service_time_seconds=service,
                    priority=workload.priority,
                    slo_seconds=workload.slo_seconds,
                    data_source="synthetic",
                )
                requests[request_id] = request
                engine.schedule(current, "request_arrival", request)
    return engine, requests


def generate_constant_requests(config, workloads, seed=None):
    seed = config.random_seed if seed is None else seed
    end = config.duration_hours * 3600.0
    segments = {
        w.workload_id: [(0.0, end, w.base_arrival_rate)]
        for w in workloads
    }
    return _generate_segmented_requests(config, workloads, segments, seed)


def generate_single_burst_requests(
    config,
    workloads,
    peak_utilization_pct=120.0,
    burst_start_minute=45.0,
    burst_duration_minute=15.0,
    seed=None,
    baseline_utilization_pct=60.0,
    reference_gpu_count=4,
):
    """Generate a single burst over a baseline synthetic workload.

    The utilisation percentages scale an illustrative workload model. They
    are not measurements from the Alibaba trace or a physical GPU.
    """
    seed = config.random_seed if seed is None else seed
    duration = config.duration_hours * 3600.0
    start = float(burst_start_minute) * 60.0
    end = start + float(burst_duration_minute) * 60.0

    if burst_duration_minute <= 0:
        raise ValueError("burst_duration_minute must be positive")
    if baseline_utilization_pct <= 0 or peak_utilization_pct <= 0:
        raise ValueError("Utilisation percentages must be positive")
    if start < 0 or end > duration:
        raise ValueError("Burst must fit inside the simulation duration")

    base, _ = scale_workloads_to_utilization(
        workloads, baseline_utilization_pct / 100.0, reference_gpu_count
    )
    multiplier = peak_utilization_pct / baseline_utilization_pct
    segments = {
        w.workload_id: [
            (0.0, start, w.base_arrival_rate),
            (start, end, w.base_arrival_rate * multiplier),
            (end, duration, w.base_arrival_rate),
        ]
        for w in base
    }
    return _generate_segmented_requests(config, base, segments, seed)
