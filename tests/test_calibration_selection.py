import pytest

from gpuflux.calibration_selection import select_calibration_candidate


def _candidate(threshold, multiplier, served, replicas):
    return {
        "uncertainty_threshold": threshold,
        "uncertainty_multiplier": multiplier,
        "worst_calibration_served_fraction": served,
        "mean_calibration_resident_replica_steps": replicas,
    }


def test_infeasible_calibration_maximizes_service_before_resource():
    candidates = [
        _candidate(0.1, 0.0, 0.80, 20),
        _candidate(0.2, 1.0, 0.90, 90),
        _candidate(0.3, 2.0, 0.90, 95),
    ]
    selected = select_calibration_candidate(
        candidates, minimum_served_fraction=0.95
    )
    assert selected["uncertainty_threshold"] == 0.2
    assert selected["feasible"] is False
    assert selected["selection_mode"] == "infeasible_best_service"
    assert selected["service_constraint_shortfall"] == pytest.approx(0.05)


def test_feasible_calibration_minimizes_resources_subject_to_service_floor():
    candidates = [
        _candidate(0.1, 0.0, 0.96, 100),
        _candidate(0.2, 1.0, 0.95, 70),
        _candidate(0.3, 2.0, 0.99, 90),
    ]
    selected = select_calibration_candidate(
        candidates, minimum_served_fraction=0.95
    )
    assert selected["uncertainty_threshold"] == 0.2
    assert selected["feasible"] is True
    assert selected["selection_mode"] == "feasible_resource_minimization"
    assert selected["service_constraint_shortfall"] == 0


def test_invalid_calibration_candidates_are_rejected():
    with pytest.raises(ValueError, match="at least one"):
        select_calibration_candidate([], minimum_served_fraction=0.95)
    with pytest.raises(ValueError, match="within"):
        select_calibration_candidate([_candidate(0.1, 0, 0.9, 1)],
                                     minimum_served_fraction=1.5)
    with pytest.raises(ValueError, match="served fraction"):
        select_calibration_candidate([_candidate(0.1, 0, 1.2, 1)],
                                     minimum_served_fraction=0.95)
