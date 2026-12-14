"""Safe, adapter-driven reconciliation of predictive GPU placement plans.

The default mode is dry-run. Applying a plan requires an explicit runtime
adapter and uses make-before-break ordering: activate targets, load and verify
new replicas, drain/remove stale replicas, then release empty GPUs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .orchestration import GPUState, OrchestrationPlan


class GPUModelRuntime(Protocol):
    """Serving-runtime contract required to apply a placement plan.

    Implementations must make load_model idempotent, stop admitting new work
    before drain_model/drain_gpu, and raise on timeout or failed readiness.
    """

    def snapshot(self) -> Sequence[GPUState]: ...
    def activate_gpu(self, gpu_id: int) -> None: ...
    def load_model(self, gpu_id: int, model_id: str) -> None: ...
    def wait_model_ready(self, gpu_id: int, model_id: str, timeout_s: float) -> bool: ...
    def drain_model(self, gpu_id: int, model_id: str, timeout_s: float) -> bool: ...
    def unload_model(self, gpu_id: int, model_id: str) -> None: ...
    def drain_gpu(self, gpu_id: int, timeout_s: float) -> bool: ...
    def deactivate_gpu(self, gpu_id: int) -> None: ...


@dataclass(frozen=True)
class ReconcileAction:
    action: str
    gpu_id: int
    model_id: str | None = None
    detail: str = ""


@dataclass
class ReconcileResult:
    applied: bool
    completed: bool
    actions: list[ReconcileAction] = field(default_factory=list)
    error: str | None = None


class GPUFluxReconciler:
    """Translate planner output into safe runtime operations.

    dry_run=True is the default and never calls mutating adapter methods.
    Execution is intentionally serial to avoid overlapping GPU mutations.
    A failed operation stops the run; already completed actions are reported
    and are not falsely rolled back.
    """

    def __init__(self, *, drain_timeout_s: float = 120.0, ready_timeout_s: float = 300.0):
        if drain_timeout_s <= 0 or ready_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        self.drain_timeout_s = float(drain_timeout_s)
        self.ready_timeout_s = float(ready_timeout_s)

    @staticmethod
    def _index(states: Sequence[GPUState]) -> dict[int, GPUState]:
        indexed = {state.gpu_id: state for state in states}
        if len(indexed) != len(states):
            raise ValueError("runtime snapshot contains duplicate GPU IDs")
        return indexed

    def reconcile(
        self,
        plan: OrchestrationPlan,
        runtime: GPUModelRuntime,
        *,
        dry_run: bool = True,
    ) -> ReconcileResult:
        before = self._index(runtime.snapshot())
        if set(plan.target_placement) != set(before):
            raise ValueError("plan GPU inventory does not match runtime snapshot")

        desired = set(plan.desired_active_gpu_ids)
        if not desired.issubset(before):
            raise ValueError("plan references GPUs absent from runtime snapshot")

        actions: list[ReconcileAction] = []

        def record(action: str, gpu_id: int, model_id: str | None = None, detail: str = ""):
            actions.append(ReconcileAction(action, gpu_id, model_id, detail))

        # Stage 1: make target GPUs available.
        for gpu_id in sorted(desired):
            if not before[gpu_id].active:
                record("activate_gpu", gpu_id, detail="target GPU must be active")
                if not dry_run:
                    runtime.activate_gpu(gpu_id)

        # Stage 2: load every missing target replica before removing any source.
        for gpu_id, models in sorted(plan.target_placement.items()):
            if gpu_id not in desired and models:
                raise ValueError(f"target GPU {gpu_id} has replicas but is not desired active")
            resident = set(before[gpu_id].loaded_models)
            for model_id in models:
                if model_id not in resident:
                    record("load_model", gpu_id, model_id, "make-before-break staging")
                    if not dry_run:
                        runtime.load_model(gpu_id, model_id)
                        if not runtime.wait_model_ready(
                            gpu_id, model_id, self.ready_timeout_s
                        ):
                            raise RuntimeError(
                                f"model {model_id} did not become ready on GPU {gpu_id}"
                            )

        # Stage 3: remove only replicas absent from the target placement.
        # Model-level draining avoids interrupting unrelated residents.
        for gpu_id, state in sorted(before.items()):
            target = set(plan.target_placement[gpu_id])
            for model_id in sorted(set(state.loaded_models) - target):
                record("drain_model", gpu_id, model_id, "stop new work and wait for in-flight requests")
                if not dry_run and not runtime.drain_model(
                    gpu_id, model_id, self.drain_timeout_s
                ):
                    raise RuntimeError(f"timed out draining {model_id} on GPU {gpu_id}")
                record("unload_model", gpu_id, model_id)
                if not dry_run:
                    runtime.unload_model(gpu_id, model_id)

        # Stage 4: release only GPUs that have no target replicas.
        for gpu_id, state in sorted(before.items()):
            if state.active and gpu_id not in desired:
                if plan.target_placement[gpu_id]:
                    raise ValueError(f"cannot deactivate GPU {gpu_id} with target replicas")
                record("drain_gpu", gpu_id, detail="final scale-down drain")
                if not dry_run and not runtime.drain_gpu(gpu_id, self.drain_timeout_s):
                    raise RuntimeError(f"timed out draining GPU {gpu_id}")
                record("deactivate_gpu", gpu_id)
                if not dry_run:
                    runtime.deactivate_gpu(gpu_id)

        if dry_run:
            return ReconcileResult(applied=False, completed=True, actions=actions)

        # Verify postconditions against a fresh runtime snapshot.
        after = self._index(runtime.snapshot())
        for gpu_id, target_models in plan.target_placement.items():
            actual = set(after[gpu_id].loaded_models)
            if actual != set(target_models):
                return ReconcileResult(
                    applied=True,
                    completed=False,
                    actions=actions,
                    error=(
                        f"postcondition failed on GPU {gpu_id}: "
                        f"expected {sorted(target_models)}, found {sorted(actual)}"
                    ),
                )
            if after[gpu_id].active != (gpu_id in desired):
                return ReconcileResult(
                    applied=True,
                    completed=False,
                    actions=actions,
                    error=f"active-state postcondition failed on GPU {gpu_id}",
                )
        return ReconcileResult(applied=True, completed=True, actions=actions)
