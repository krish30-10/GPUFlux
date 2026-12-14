import pytest

from gpuflux.adaptive_margin import (
    evaluate_validation_selected_margin,
    select_safety_margin,
)
from gpuflux.multi_model_placement import ModelSpec, PlacementConfig


def _row(margin, scenario, served):
    return {
        "safety_margin": margin,
        "forecast_scenario": scenario,
        "load_delay_steps": 0,
        "served_fraction": served,
    }


def test_selects_smallest_margin_meeting_worst_case_calibration_target():
    rows = [
        _row(0.0, "under", 0.80), _row(0.0, "normal", 1.0),
        _row(0.1, "under", 0.96), _row(0.1, "normal", 1.0),
        _row(0.25, "under", 0.98), _row(0.25, "normal", 1.0),
    ]
    result = select_safety_margin(rows, (0.0, 0.1, 0.25), minimum_served_fraction=0.95)
    assert result["selected_margin"] == pytest.approx(0.1)
    assert result["calibration_feasible"] is True
    assert result["calibration_worst_case_served_fraction"] == pytest.approx(0.96)


def test_fallback_chooses_best_worst_case_then_smallest_margin():
    rows = [_row(0.0, "a", 0.80), _row(0.1, "a", 0.85),
            _row(0.25, "a", 0.85)]
    result = select_safety_margin(rows, (0.0, 0.1, 0.25), minimum_served_fraction=0.95)
    assert result["selected_margin"] == pytest.approx(0.1)
    assert result["calibration_feasible"] is False


def test_selector_rejects_missing_calibration_coverage():
    with pytest.raises(ValueError, match="cover"):
        select_safety_margin([_row(0.0, "a", 1.0)], (0.0, 0.1))


def test_selector_rejects_delayed_only_calibration():
    row = _row(0.0, "a", 1.0)
    row["load_delay_steps"] = 1
    with pytest.raises(ValueError, match="zero-delay"):
        select_safety_margin([row], (0.0,))


def test_calibration_and_test_scenarios_must_be_disjoint():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_validation_selected_margin(
            models, PlacementConfig(2, 8),
            calibration_scenarios={"same": 0.75},
            test_scenarios={"same": 0.8},
        )


def test_held_out_evaluation_keeps_test_scenarios_out_of_selection():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    selection, calibration, test = evaluate_validation_selected_margin(
        models, PlacementConfig(2, 8),
        calibration_scenarios={"cal_under": 0.75, "cal_normal": 1.0},
        test_scenarios={"test_under": 0.70, "test_mild": 0.80},
        delays=(0,), steps=12, burst_length=3,
    )
    assert selection["calibration_scenarios"] == ["cal_normal", "cal_under"]
    assert {r["forecast_scenario"] for r in calibration} == {"cal_under", "cal_normal"}
    assert {r["forecast_scenario"] for r in test} == {"test_under", "test_mild"}
    assert all(r["evaluation_partition"] == "test" for r in test)
    assert all(r["selected_margin"] == selection["selected_margin"] for r in test)
    assert any(r["policy_label"] == "validation_selected" for r in test)
