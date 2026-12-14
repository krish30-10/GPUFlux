"""GPUFlux V2 replica scheduler extracted from notebook cell 756."""
from collections import deque
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SchedulerConfig:
    min_replicas: int = 1
    max_replicas: int = 4
    interval_seconds: float = 57.0
    scale_down_ratio: float = 0.70
    scale_down_confirmations: int = 2
    def __post_init__(self):
        if self.min_replicas < 1 or self.max_replicas < self.min_replicas:
            raise ValueError("Invalid replica bounds")
        if self.interval_seconds <= 0 or not 0 < self.scale_down_ratio < 1 or self.scale_down_confirmations < 1:
            raise ValueError("Invalid scheduler configuration")

def simulate_v2(actual, forecasts, threshold, delay_intervals=0, config=SchedulerConfig()):
    """Run V2 with bounded replicas, delayed provisioning and confirmed scale-down."""
    actual, forecasts = np.asarray(actual, float), np.asarray(forecasts, float)
    if actual.ndim != 1 or forecasts.ndim != 1 or actual.shape != forecasts.shape or not len(actual):
        raise ValueError("actual and forecasts must be non-empty equal-length 1-D arrays")
    if not np.isfinite(actual).all() or not np.isfinite(forecasts).all():
        raise ValueError("actual and forecasts must be finite")
    if threshold <= 0 or delay_intervals < 0:
        raise ValueError("threshold must be positive and delay nonnegative")
    replicas, pending, down_counter = config.min_replicas, None, 0
    ups = downs = 0
    allocated, capacities = [], []
    pending_queue = deque()
    for forecast in forecasts:
        if pending_queue:
            updated = deque()
            for target, remaining in pending_queue:
                remaining -= 1
                if remaining <= 0: pending = target
                else: updated.append((target, remaining))
            pending_queue = updated
        if pending is not None:
            if pending > replicas: ups += 1
            elif pending < replicas: downs += 1
            replicas, pending = pending, None
        desired = int(np.ceil(forecast / threshold))
        desired = max(config.min_replicas, min(config.max_replicas, desired))
        if desired > replicas:
            down_counter = 0
            if not pending_queue:
                if delay_intervals == 0:
                    replicas = desired; ups += 1
                else: pending_queue.append((desired, delay_intervals))
        elif desired < replicas:
            if forecast < config.scale_down_ratio * threshold * replicas:
                down_counter += 1
            else: down_counter = 0
            if down_counter >= config.scale_down_confirmations and not pending_queue:
                target = max(config.min_replicas, desired)
                if delay_intervals == 0:
                    replicas = target; downs += 1
                else: pending_queue.append((target, delay_intervals))
                down_counter = 0
        else: down_counter = 0
        allocated.append(replicas); capacities.append(replicas * threshold)
    allocation, capacity = np.asarray(allocated), np.asarray(capacities, float)
    under = actual > capacity
    under_gap, idle_gap = np.maximum(actual-capacity, 0), np.maximum(capacity-actual, 0)
    efficiency = np.minimum(actual / np.maximum(capacity, 1e-9), 1.0)
    metrics = {
        "policy":"GPUFlux V2", "threshold":float(threshold),
        "delay_intervals":int(delay_intervals),
        "delay_seconds":float(delay_intervals*config.interval_seconds),
        "observations":int(len(actual)), "mean_replicas":float(allocation.mean()),
        "allocated_replica_hours":float(allocation.sum()*config.interval_seconds/3600),
        "underprovisioned_intervals_pct":float(under.mean()*100),
        "underprovisioned_capacity_gap_pct_point_hours":float(under_gap.sum()*config.interval_seconds/3600),
        "idle_capacity_gap_pct_point_hours":float(idle_gap.sum()*config.interval_seconds/3600),
        "utilization_efficiency_pct":float(efficiency.mean()*100),
        "scale_up_events":int(ups), "scale_down_events":int(downs),
        "maximum_replicas":int(allocation.max())
    }
    return metrics, allocation, capacity
