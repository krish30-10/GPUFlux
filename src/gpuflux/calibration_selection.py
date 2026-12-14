"""Service-first selection of a calibrated scheduling configuration."""
from __future__ import annotations

from math import isfinite
from typing import Mapping, Sequence


def select_calibration_candidate(
    candidates: Sequence[Mapping[str, float]],
    *,
    minimum_served_fraction: float,
) -> dict:
    """Select feasible low-resource policy, or best-service infeasible policy.

    Feasible candidates meet the predeclared service floor; among them resource
    use is minimized. If none are feasible, maximize worst-case service first,
    then minimize resident replica-steps. The returned mode exposes infeasibility.
    """
    if not candidates:
        raise ValueError("at least one calibration candidate is required")
    if not isfinite(minimum_served_fraction) or not 0 <= minimum_served_fraction <= 1:
        raise ValueError("minimum_served_fraction must be finite and within [0, 1]")
    normalized = []
    for candidate in candidates:
        served = float(candidate["worst_calibration_served_fraction"])
        resource = float(candidate["mean_calibration_resident_replica_steps"])
        if not isfinite(served) or not 0 <= served <= 1:
            raise ValueError("candidate served fraction must be finite and within [0, 1]")
        if not isfinite(resource) or resource < 0:
            raise ValueError("candidate resource use must be nonnegative and finite")
        normalized.append((dict(candidate), served, resource))
    feasible = [item for item in normalized if item[1] >= minimum_served_fraction]
    if feasible:
        selected = min(
            feasible,
            key=lambda item: (
                item[2], -item[1],
                float(item[0]["uncertainty_multiplier"]),
                float(item[0]["uncertainty_threshold"]),
            ),
        )
        mode = "feasible_resource_minimization"
    else:
        selected = min(
            normalized,
            key=lambda item: (
                -item[1], item[2],
                float(item[0]["uncertainty_multiplier"]),
                float(item[0]["uncertainty_threshold"]),
            ),
        )
        mode = "infeasible_best_service"
    result = selected[0]
    result["feasible"] = selected[1] >= minimum_served_fraction
    result["selection_mode"] = mode
    result["service_constraint"] = minimum_served_fraction
    result["service_constraint_shortfall"] = max(
        0.0, minimum_served_fraction - selected[1]
    )
    return result
