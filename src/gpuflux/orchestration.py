"""Predictive GPU orchestration planning.

This module is the first integration boundary for the GPUFlux controller. It
turns model-level demand forecasts and a live GPU inventory snapshot into a
side-effect-free placement and capacity plan. It does not provision hardware,
load weights, or execute migrations; an adapter must apply the returned plan.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    memory_gib: float
    capacity_units_per_replica: float
    min_replicas: int = 0
    max_replicas: int | None = None

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id is required")
        if not isfinite(self.memory_gib) or self.memory_gib <= 0:
            raise ValueError("memory_gib must be positive and finite")
        if (not isfinite(self.capacity_units_per_replica)
                or self.capacity_units_per_replica <= 0):
            raise ValueError("capacity_units_per_replica must be positive and finite")
        if not isinstance(self.min_replicas, int) or self.min_replicas < 0:
            raise ValueError("min_replicas must be a nonnegative integer")
        if self.max_replicas is not None and (
            not isinstance(self.max_replicas, int)
            or self.max_replicas < self.min_replicas
        ):
            raise ValueError("max_replicas must be >= min_replicas")


@dataclass(frozen=True)
class GPUState:
    gpu_id: int
    memory_capacity_gib: float
    active: bool = True
    loaded_models: tuple[str, ...] = ()
    active_requests: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.gpu_id, int) or self.gpu_id < 0:
            raise ValueError("gpu_id must be a nonnegative integer")
        if not isfinite(self.memory_capacity_gib) or self.memory_capacity_gib <= 0:
            raise ValueError("GPU memory capacity must be positive and finite")
        if self.active_requests < 0:
            raise ValueError("active_requests cannot be negative")
        if len(set(self.loaded_models)) != len(self.loaded_models):
            raise ValueError("A GPU cannot host duplicate replicas of one model")


@dataclass(frozen=True)
class ModelDemandForecast:
    model_id: str
    demand_units: float
    issued_at_s: float
    target_at_s: float

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("forecast model_id is required")
        if not isfinite(self.demand_units) or self.demand_units < 0:
            raise ValueError("demand_units must be nonnegative and finite")
        if not (isfinite(self.issued_at_s) and isfinite(self.target_at_s)):
            raise ValueError("forecast timestamps must be finite")
        if self.issued_at_s >= self.target_at_s:
            raise ValueError("forecast must be issued before its target")


@dataclass(frozen=True)
class OrchestrationConfig:
    target_utilization: float = 0.70
    min_active_gpus: int = 0
    max_active_gpus: int | None = None
    allow_scale_down: bool = True

    def __post_init__(self) -> None:
        if not isfinite(self.target_utilization) or not (
            0 < self.target_utilization <= 1
        ):
            raise ValueError("target_utilization must be in (0, 1]")
        if not isinstance(self.min_active_gpus, int) or self.min_active_gpus < 0:
            raise ValueError("min_active_gpus must be a nonnegative integer")
        if self.max_active_gpus is not None and (
            not isinstance(self.max_active_gpus, int)
            or self.max_active_gpus < max(1, self.min_active_gpus)
        ):
            raise ValueError("max_active_gpus must be >= min_active_gpus")


@dataclass(frozen=True)
class ReplicaMigration:
    model_id: str
    source_gpu_id: int
    target_gpu_id: int


@dataclass(frozen=True)
class OrchestrationPlan:
    decision_time_s: float
    target_time_s: float
    target_placement: Mapping[int, tuple[str, ...]]
    desired_active_gpu_ids: tuple[int, ...]
    scale_up_gpu_ids: tuple[int, ...]
    scale_down_gpu_ids: tuple[int, ...]
    migrations: tuple[ReplicaMigration, ...]
    replicas_by_model: Mapping[str, int]
    unserved_demand_units_by_model: Mapping[str, float]
    estimated_capacity_by_model: Mapping[str, float]
    warnings: tuple[str, ...]


class GPUFluxOrchestrator:
    """Compute a conservative, deterministic placement/capacity plan.

    The planner is deliberately side-effect free. It preserves replicas on
    GPUs with active requests, prefers already-active GPUs, respects per-GPU
    memory, and only recommends scale-down for idle GPUs with no target
    replicas. A runtime adapter is responsible for applying and verifying it.
    """

    def __init__(self, config: OrchestrationConfig | None = None):
        self.config = config or OrchestrationConfig()

    def plan(
        self,
        *,
        now_s: float,
        models: Sequence[ModelProfile],
        forecasts: Sequence[ModelDemandForecast],
        gpus: Sequence[GPUState],
    ) -> OrchestrationPlan:
        if not isfinite(now_s):
            raise ValueError("now_s must be finite")
        if not models or not gpus:
            raise ValueError("at least one model and one GPU are required")

        model_by_id = {m.model_id: m for m in models}
        gpu_by_id = {g.gpu_id: g for g in gpus}
        if len(model_by_id) != len(models):
            raise ValueError("model_id values must be unique")
        if len(gpu_by_id) != len(gpus):
            raise ValueError("gpu_id values must be unique")
        if self.config.max_active_gpus is not None and (
            self.config.max_active_gpus > len(gpus)
        ):
            raise ValueError("max_active_gpus exceeds inventory size")
        if self.config.min_active_gpus > len(gpus):
            raise ValueError("min_active_gpus exceeds inventory size")

        forecast_by_model = {f.model_id: f for f in forecasts}
        if len(forecast_by_model) != len(forecasts):
            raise ValueError("one forecast per model is required")
        if set(forecast_by_model) != set(model_by_id):
            raise ValueError("forecasts must cover every configured model exactly")
        target_times = {f.target_at_s for f in forecasts}
        if len(target_times) != 1:
            raise ValueError("all model forecasts must share one target timestamp")
        target_time = next(iter(target_times))
        if target_time <= now_s:
            raise ValueError("forecast target must be in the future")
        if any(f.issued_at_s > now_s for f in forecasts):
            raise ValueError("cannot use a forecast issued after decision time")

        for gpu in gpus:
            unknown = set(gpu.loaded_models) - set(model_by_id)
            if unknown:
                raise ValueError(
                    f"GPU {gpu.gpu_id} contains unknown models: {sorted(unknown)}"
                )
            used = sum(model_by_id[name].memory_gib for name in gpu.loaded_models)
            if used > gpu.memory_capacity_gib + 1e-9:
                raise ValueError(f"GPU {gpu.gpu_id} is already over memory capacity")

        required: dict[str, int] = {}
        warnings: list[str] = []
        for model_id, profile in model_by_id.items():
            demand = forecast_by_model[model_id].demand_units
            count = max(
                profile.min_replicas,
                ceil(demand / (
                    profile.capacity_units_per_replica
                    * self.config.target_utilization
                ) - 1e-12),
            )
            if profile.max_replicas is not None and count > profile.max_replicas:
                warnings.append(
                    f"{model_id}: required replicas capped at {profile.max_replicas}"
                )
                count = profile.max_replicas
            required[model_id] = count

        placement: dict[int, list[str]] = {gpu_id: [] for gpu_id in gpu_by_id}
        pinned_count = {name: 0 for name in model_by_id}
        for gpu in sorted(gpus, key=lambda item: item.gpu_id):
            if gpu.active_requests:
                placement[gpu.gpu_id].extend(gpu.loaded_models)
                for name in gpu.loaded_models:
                    pinned_count[name] += 1

        if any(pinned_count[name] > required[name] for name in model_by_id):
            warnings.append(
                "Active requests pin replicas above forecast demand; scale-down deferred"
            )

        # Retain existing replicas before creating new ones. Busy replicas are
        # pinned; idle replicas are retained deterministically while needed.
        for name in model_by_id:
            retained = pinned_count[name]
            candidates = [
                gpu for gpu in sorted(gpus, key=lambda item: (not item.active, item.gpu_id))
                if name in gpu.loaded_models and not gpu.active_requests
            ]
            for gpu in candidates:
                if retained >= required[name]:
                    break
                placement[gpu.gpu_id].append(name)
                retained += 1

        unplaced: dict[str, int] = {
            name: max(0, required[name] - sum(name in values for values in placement.values()))
            for name in model_by_id
        }

        # Place missing replicas with best-fit memory, preferring active GPUs.
        for name in sorted(
            model_by_id,
            key=lambda item: (
                -(model_by_id[item].memory_gib),
                -unplaced[item],
                item,
            ),
        ):
            profile = model_by_id[name]
            for _ in range(unplaced[name]):
                candidates = []
                for gpu in gpus:
                    residents = placement[gpu.gpu_id]
                    if name in residents:
                        continue
                    used = sum(model_by_id[x].memory_gib for x in residents)
                    free_after = gpu.memory_capacity_gib - used - profile.memory_gib
                    if free_after < -1e-9:
                        continue
                    candidates.append((
                        not gpu.active,
                        free_after,
                        gpu.gpu_id,
                    ))
                if not candidates:
                    warnings.append(f"{name}: insufficient GPU memory for a replica")
                    break
                selected = min(candidates)[2]
                placement[selected].append(name)

        nonempty = {
            gpu_id for gpu_id, residents in placement.items() if residents
        }
        pinned_gpu_ids = {g.gpu_id for g in gpus if g.active_requests}
        desired = nonempty | pinned_gpu_ids

        # Honour minimum active capacity without inventing model replicas.
        active_now = {g.gpu_id for g in gpus if g.active}
        while len(desired) < self.config.min_active_gpus:
            candidates = sorted(
                (g for g in gpus if g.gpu_id not in desired),
                key=lambda g: (not g.active, g.gpu_id),
            )
            if not candidates:
                break
            desired.add(candidates[0].gpu_id)

        max_active = self.config.max_active_gpus or len(gpus)
        if len(desired) > max_active:
            warnings.append(
                "Desired placement exceeds max_active_gpus; capacity is not silently dropped"
            )

        # A busy GPU is never recommended for scale-down. If scale-down is
        # disabled, preserve every currently active GPU.
        if not self.config.allow_scale_down:
            desired |= active_now
        scale_up = tuple(sorted(desired - active_now))
        scale_down = tuple(sorted(
            gpu_id for gpu_id in active_now - desired
            if not gpu_by_id[gpu_id].active_requests
        ))

        # Pair removed idle replicas with newly created replicas of the same
        # model as migration suggestions. Remaining new replicas are cold loads.
        removed: dict[str, list[int]] = {name: [] for name in model_by_id}
        added: dict[str, list[int]] = {name: [] for name in model_by_id}
        for gpu in gpus:
            old = set(gpu.loaded_models)
            new = set(placement[gpu.gpu_id])
            for name in old - new:
                if not gpu.active_requests:
                    removed[name].append(gpu.gpu_id)
            for name in new - old:
                added[name].append(gpu.gpu_id)
        migrations = []
        for name in model_by_id:
            for source, target in zip(sorted(removed[name]), sorted(added[name])):
                migrations.append(ReplicaMigration(name, source, target))

        estimated_capacity = {
            name: sum(
                model_by_id[name].capacity_units_per_replica
                for residents in placement.values() if name in residents
            )
            for name in model_by_id
        }
        unserved = {
            name: max(
                0.0,
                forecast_by_model[name].demand_units
                - estimated_capacity[name] * self.config.target_utilization,
            )
            for name in model_by_id
        }
        for name, amount in unserved.items():
            if amount > 1e-9:
                warnings.append(
                    f"{name}: forecast demand shortfall of {amount:.6g} capacity units"
                )

        return OrchestrationPlan(
            decision_time_s=float(now_s),
            target_time_s=float(target_time),
            target_placement={
                gpu_id: tuple(sorted(residents))
                for gpu_id, residents in sorted(placement.items())
            },
            desired_active_gpu_ids=tuple(sorted(desired)),
            scale_up_gpu_ids=scale_up,
            scale_down_gpu_ids=scale_down,
            migrations=tuple(migrations),
            replicas_by_model={
                name: sum(name in residents for residents in placement.values())
                for name in model_by_id
            },
            unserved_demand_units_by_model=unserved,
            estimated_capacity_by_model=estimated_capacity,
            warnings=tuple(warnings),
        )
