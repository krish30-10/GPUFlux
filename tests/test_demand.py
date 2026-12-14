import pytest

from gpuflux.demand import DemandForecasterConfig, ModelDemandForecaster


def test_forecaster_converts_per_model_arrivals_and_backlog_to_rates():
    forecaster = ModelDemandForecaster(
        ["chat", "embed"],
        DemandForecasterConfig(
            observation_window_seconds=10,
            forecast_horizon_seconds=20,
            ewma_alpha=0.5,
        ),
    )
    forecasts = forecaster.observe(
        timestamp_s=100,
        arrivals_by_model={"chat": 20, "embed": 10},
        queued_by_model={"chat": 10, "embed": 0},
    )
    by_model = {item.model_id: item for item in forecasts}
    assert by_model["chat"].demand_units == pytest.approx(2.5)
    assert by_model["embed"].demand_units == pytest.approx(1.0)
    assert by_model["chat"].issued_at_s == 100
    assert by_model["chat"].target_at_s == 120


def test_forecaster_uses_ewma_to_smooth_arrival_rate():
    forecaster = ModelDemandForecaster(
        ["chat"],
        DemandForecasterConfig(observation_window_seconds=10, ewma_alpha=0.25),
    )
    first = forecaster.observe(
        timestamp_s=10, arrivals_by_model={"chat": 20}, queued_by_model={}
    )[0]
    second = forecaster.observe(
        timestamp_s=20, arrivals_by_model={"chat": 0}, queued_by_model={}
    )[0]
    assert first.demand_units == pytest.approx(2.0)
    assert second.demand_units == pytest.approx(1.5)


def test_forecaster_projects_rising_rate_to_forecast_horizon():
    forecaster = ModelDemandForecaster(
        ["chat"],
        DemandForecasterConfig(
            observation_window_seconds=15,
            forecast_horizon_seconds=60,
            ewma_alpha=0.5,
            trend_weight=0.5,
        ),
    )
    first = forecaster.observe(
        timestamp_s=100, arrivals_by_model={"chat": 15}, queued_by_model={}
    )[0]
    second = forecaster.observe(
        timestamp_s=115, arrivals_by_model={"chat": 45}, queued_by_model={}
    )[0]

    # Raw rates rise from 1 to 3 req/s. EWMA is 2 req/s; the
    # slope projection contributes 0.5 * (2/15) * 60 = 4 req/s.
    assert first.demand_units == pytest.approx(1.0)
    assert second.demand_units == pytest.approx(6.0)
    assert forecaster.trend_by_model["chat"] == pytest.approx(2 / 15)
    assert second.target_at_s == pytest.approx(175)


def test_forecaster_clamps_downward_projection_at_zero():
    forecaster = ModelDemandForecaster(
        ["chat"],
        DemandForecasterConfig(
            observation_window_seconds=10,
            forecast_horizon_seconds=60,
            ewma_alpha=0.5,
            trend_weight=1.0,
        ),
    )
    forecaster.observe(
        timestamp_s=10, arrivals_by_model={"chat": 100}, queued_by_model={}
    )
    second = forecaster.observe(
        timestamp_s=20, arrivals_by_model={"chat": 0}, queued_by_model={}
    )[0]
    assert second.demand_units >= 0



def test_forecaster_uses_actual_elapsed_observation_duration_when_provided():
    forecaster = ModelDemandForecaster(
        ["chat"],
        DemandForecasterConfig(
            observation_window_seconds=15,
            forecast_horizon_seconds=60,
            ewma_alpha=1.0,
        ),
    )
    forecast = forecaster.observe(
        timestamp_s=100,
        arrivals_by_model={"chat": 30},
        queued_by_model={},
        observation_duration_seconds=30,
    )[0]
    assert forecast.demand_units == pytest.approx(1.0)


def test_forecaster_rejects_unknown_models_invalid_counts_and_nonmonotonic_time():
    forecaster = ModelDemandForecaster(["chat"])
    with pytest.raises(ValueError, match="Unknown models"):
        forecaster.observe(
            timestamp_s=10, arrivals_by_model={"other": 1}, queued_by_model={}
        )
    with pytest.raises(ValueError, match="nonnegative integer"):
        forecaster.observe(
            timestamp_s=10, arrivals_by_model={"chat": -1}, queued_by_model={}
        )
    forecaster.observe(timestamp_s=10, arrivals_by_model={}, queued_by_model={})
    with pytest.raises(ValueError, match="strictly increasing"):
        forecaster.observe(timestamp_s=10, arrivals_by_model={}, queued_by_model={})


def test_forecaster_config_validates_window_horizon_alpha_and_trend_weight():
    with pytest.raises(ValueError):
        DemandForecasterConfig(observation_window_seconds=0)
    with pytest.raises(ValueError):
        DemandForecasterConfig(forecast_horizon_seconds=0)
    with pytest.raises(ValueError):
        DemandForecasterConfig(ewma_alpha=0)
    with pytest.raises(ValueError):
        DemandForecasterConfig(trend_weight=1.1)
