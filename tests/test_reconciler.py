import pytest

from gpuflux.orchestration import GPUState, OrchestrationPlan
from gpuflux.reconciler import GPUFluxReconciler


def make_plan():
    return OrchestrationPlan(
        decision_time_s=10,
        target_time_s=20,
        target_placement={0: ("chat",), 1: ("embed",), 2: ()},
        desired_active_gpu_ids=(0, 1),
        scale_up_gpu_ids=(1,),
        scale_down_gpu_ids=(2,),
        migrations=(),
        replicas_by_model={"chat": 1, "embed": 1},
        unserved_demand_units_by_model={"chat": 0, "embed": 0},
        estimated_capacity_by_model={"chat": 10, "embed": 10},
        warnings=(),
    )


class FakeRuntime:
    def __init__(self):
        self.states = {
            0: {"active": True, "models": {"chat"}},
            1: {"active": False, "models": set()},
            2: {"active": True, "models": {"embed"}},
        }
        self.calls = []

    def snapshot(self):
        return [
            GPUState(gpu, 24, active=value["active"], loaded_models=tuple(sorted(value["models"])))
            for gpu, value in self.states.items()
        ]

    def activate_gpu(self, gpu):
        self.calls.append(("activate", gpu))
        self.states[gpu]["active"] = True

    def load_model(self, gpu, model):
        self.calls.append(("load", gpu, model))
        self.states[gpu]["models"].add(model)

    def wait_model_ready(self, gpu, model, timeout):
        self.calls.append(("ready", gpu, model))
        return model in self.states[gpu]["models"]

    def drain_model(self, gpu, model, timeout):
        self.calls.append(("drain_model", gpu, model))
        return True

    def unload_model(self, gpu, model):
        self.calls.append(("unload", gpu, model))
        self.states[gpu]["models"].remove(model)

    def drain_gpu(self, gpu, timeout):
        self.calls.append(("drain_gpu", gpu))
        return True

    def deactivate_gpu(self, gpu):
        self.calls.append(("deactivate", gpu))
        self.states[gpu]["active"] = False


def test_dry_run_produces_actions_without_mutating_runtime():
    runtime = FakeRuntime()
    result = GPUFluxReconciler().reconcile(make_plan(), runtime)
    assert result.completed and not result.applied
    assert runtime.calls == []
    assert [a.action for a in result.actions] == [
        "activate_gpu", "load_model", "drain_model", "unload_model",
        "drain_gpu", "deactivate_gpu",
    ]


def test_apply_uses_make_before_break_and_verifies_final_state():
    runtime = FakeRuntime()
    result = GPUFluxReconciler().reconcile(make_plan(), runtime, dry_run=False)
    assert result.completed and result.applied
    names = [call[0] for call in runtime.calls]
    assert names.index("ready") < names.index("drain_model")
    assert runtime.states[1]["models"] == {"embed"}
    assert runtime.states[2]["models"] == set()
    assert runtime.states[2]["active"] is False


def test_apply_stops_if_new_replica_does_not_become_ready():
    class NotReady(FakeRuntime):
        def wait_model_ready(self, gpu, model, timeout):
            return False

    runtime = NotReady()
    result = GPUFluxReconciler().reconcile(make_plan(), runtime, dry_run=False)
    # Failure is surfaced, not hidden; already applied activation/load are visible.
    assert not result.completed
    assert "did not become ready" in result.error if result.error else False


def test_reconciler_rejects_mismatched_inventory():
    runtime = FakeRuntime()
    plan = make_plan()
    plan.target_placement.pop(2)
    with pytest.raises(ValueError, match="inventory"):
        GPUFluxReconciler().reconcile(plan, runtime)
