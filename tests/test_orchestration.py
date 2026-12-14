import pytest

from gpuflux.orchestration import (
    GPUFluxOrchestrator,
    GPUState,
    ModelDemandForecast,
    ModelProfile,
    OrchestrationConfig,
)


MODELS = [
    ModelProfile("chat", memory_gib=20, capacity_units_per_replica=10),
    ModelProfile("embed", memory_gib=10, capacity_units_per_replica=20),
]
FORECASTS = [
    ModelDemandForecast("chat", 14, issued_at_s=90, target_at_s=120),
    ModelDemandForecast("embed", 15, issued_at_s=90, target_at_s=120),
]


def test_predictive_plan_sizes_and_places_replicas_under_memory_limit():
    gpus = [
        GPUState(0, 40, active=True),
        GPUState(1, 40, active=True),
        GPUState(2, 40, active=False),
    ]
    plan = GPUFluxOrchestrator().plan(
        now_s=100, models=MODELS, forecasts=FORECASTS, gpus=gpus
    )
    assert plan.replicas_by_model == {"chat": 2, "embed": 2}
    assert plan.desired_active_gpu_ids == (0, 1)
    assert all(len(set(v)) == len(v) for v in plan.target_placement.values())
    assert all(
        sum(dict((m.model_id, m.memory_gib) for m in MODELS)[name] for name in residents) <= 40
        for residents in plan.target_placement.values()
    )
    assert plan.unserved_demand_units_by_model == {"chat": 0, "embed": 0}


def test_existing_resident_replicas_are_preferred_and_idle_gpu_can_scale_down():
    gpus = [
        GPUState(0, 40, active=True, loaded_models=("chat",)),
        GPUState(1, 40, active=True, loaded_models=("embed",)),
        GPUState(2, 40, active=True),
    ]
    forecasts = [
        ModelDemandForecast("chat", 5, 90, 120),
        ModelDemandForecast("embed", 5, 90, 120),
    ]
    plan = GPUFluxOrchestrator().plan(
        now_s=100, models=MODELS, forecasts=forecasts, gpus=gpus
    )
    assert plan.target_placement[0] == ("chat",)
    assert plan.target_placement[1] == ("embed",)
    assert plan.scale_down_gpu_ids == (2,)


def test_busy_gpu_replica_is_pinned_and_never_scaled_down():
    gpus = [
        GPUState(0, 40, active=True, loaded_models=("chat",), active_requests=1),
        GPUState(1, 40, active=True, loaded_models=("embed",)),
    ]
    forecasts = [
        ModelDemandForecast("chat", 0, 90, 120),
        ModelDemandForecast("embed", 0, 90, 120),
    ]
    plan = GPUFluxOrchestrator().plan(
        now_s=100, models=MODELS, forecasts=forecasts, gpus=gpus
    )
    assert plan.target_placement[0] == ("chat",)
    assert 0 in plan.desired_active_gpu_ids
    assert 0 not in plan.scale_down_gpu_ids
    assert any("scale-down deferred" in warning for warning in plan.warnings)


def test_forecasts_cannot_be_from_the_future_or_target_the_past():
    gpus = [GPUState(0, 40)]
    future_issue = [
        ModelDemandForecast("chat", 1, 101, 120),
        ModelDemandForecast("embed", 1, 90, 120),
    ]
    with pytest.raises(ValueError, match="issued after"):
        GPUFluxOrchestrator().plan(
            now_s=100, models=MODELS, forecasts=future_issue, gpus=gpus
        )


def test_memory_shortfall_is_reported_not_hidden():
    models = [ModelProfile("large", 100, 10)]
    forecasts = [ModelDemandForecast("large", 25, 90, 120)]
    plan = GPUFluxOrchestrator().plan(
        now_s=100, models=models, forecasts=forecasts,
        gpus=[GPUState(0, 40), GPUState(1, 40)],
    )
    assert plan.replicas_by_model["large"] == 0
    assert plan.unserved_demand_units_by_model["large"] == 25
    assert any("insufficient GPU memory" in warning for warning in plan.warnings)


def test_scale_down_can_be_disabled_and_minimum_gpu_floor_is_respected():
    config = OrchestrationConfig(min_active_gpus=2, allow_scale_down=False)
    plan = GPUFluxOrchestrator(config).plan(
        now_s=100, models=MODELS,
        forecasts=[
            ModelDemandForecast("chat", 0, 90, 120),
            ModelDemandForecast("embed", 0, 90, 120),
        ],
        gpus=[GPUState(0, 40, active=True), GPUState(1, 40, active=True)],
    )
    assert plan.desired_active_gpu_ids == (0, 1)
    assert plan.scale_down_gpu_ids == ()
