"""Per-model online demand estimation from request and queue observations.

The estimator is independent of the telemetry replay dataset: callers provide
real per-model arrival counts and queue depths from their serving layer.
Rates are requests/second, so ModelProfile capacity values must be calibrated
in requests/second as well.

An optional damped linear-trend projection estimates demand at the configured
forecast horizon. It is intentionally opt-in (trend_weight=0 by default) so
existing EWMA-only experiments remain reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

from .orchestration import ModelDemandForecast


@dataclass(frozen=True)
class DemandForecasterConfig:
    observation_window_seconds: float = 10.0
    forecast_horizon_seconds: float = 30.0
    ewma_alpha: float = 0.35
    trend_weight: float = 0.0

    def __post_init__(self) -> None:
        if not isfinite(self.observation_window_seconds) or self.observation_window_seconds <= 0:
            raise ValueError("observation_window_seconds must be positive and finite")
        if not isfinite(self.forecast_horizon_seconds) or self.forecast_horizon_seconds <= 0:
            raise ValueError("forecast_horizon_seconds must be positive and finite")
        if not isfinite(self.ewma_alpha) or not 0 < self.ewma_alpha <= 1:
            raise ValueError("ewma_alpha must be in (0, 1]")
        if not isfinite(self.trend_weight) or not 0 <= self.trend_weight <= 1:
            raise ValueError("trend_weight must be in [0, 1]")


class ModelDemandForecaster:
    """EWMA arrival-rate forecaster with optional trend and backlog pressure.

    Each observe() call represents one completed observation window. Callers
    may provide its actual elapsed duration; otherwise the configured window
    duration is used. The baseline forecast is:
        EWMA(arrivals / window_seconds) + queued_requests / horizon_seconds

    When trend_weight > 0, a linear rate-of-change estimate from consecutive
    windows is projected across the forecast horizon and blended with the
    EWMA. The projected rate is clamped at zero. This is a lightweight online
    trend extrapolation, not a learned or seasonality-aware workload model.
    """

    def __init__(
        self,
        model_ids: Sequence[str],
        config: DemandForecasterConfig | None = None,
    ) -> None:
        ids = tuple(model_ids)
        if not ids or any(not isinstance(x, str) or not x for x in ids):
            raise ValueError("model_ids must contain non-empty strings")
        if len(ids) != len(set(ids)):
            raise ValueError("model_ids must be unique")
        self.model_ids = ids
        self.config = config or DemandForecasterConfig()
        self._arrival_rate: dict[str, float] = {}
        self._last_raw_rate: dict[str, float] = {}
        self._last_trend: dict[str, float] = {model_id: 0.0 for model_id in ids}
        self._samples: dict[str, int] = {model_id: 0 for model_id in ids}
        self._last_observation_time_s: float | None = None

    @property
    def samples_by_model(self) -> Mapping[str, int]:
        return dict(self._samples)

    @property
    def trend_by_model(self) -> Mapping[str, float]:
        """Latest observed arrival-rate slope in requests/second²."""
        return dict(self._last_trend)

    def observe(
        self,
        *,
        timestamp_s: float,
        arrivals_by_model: Mapping[str, int],
        queued_by_model: Mapping[str, int],
        observation_duration_seconds: float | None = None,
    ) -> tuple[ModelDemandForecast, ...]:
        if not isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be nonnegative and finite")
        if self._last_observation_time_s is not None and timestamp_s <= self._last_observation_time_s:
            raise ValueError("observation timestamps must be strictly increasing")

        unknown = (set(arrivals_by_model) | set(queued_by_model)) - set(self.model_ids)
        if unknown:
            raise ValueError(f"Unknown models in observation: {sorted(unknown)}")

        duration = (
            self.config.observation_window_seconds
            if observation_duration_seconds is None
            else observation_duration_seconds
        )
        if not isfinite(duration) or duration <= 0:
            raise ValueError("observation_duration_seconds must be positive and finite")

        observed_rates: dict[str, float] = {}
        for model_id in self.model_ids:
            arrivals = arrivals_by_model.get(model_id, 0)
            queued = queued_by_model.get(model_id, 0)
            if not isinstance(arrivals, int) or isinstance(arrivals, bool) or arrivals < 0:
                raise ValueError(f"{model_id}: arrivals must be a nonnegative integer")
            if not isinstance(queued, int) or isinstance(queued, bool) or queued < 0:
                raise ValueError(f"{model_id}: queued count must be a nonnegative integer")
            observed_rates[model_id] = arrivals / duration

        elapsed = (
            None if self._last_observation_time_s is None
            else float(timestamp_s) - self._last_observation_time_s
        )
        alpha = self.config.ewma_alpha
        horizon = self.config.forecast_horizon_seconds
        forecasts = []

        for model_id, rate in observed_rates.items():
            previous_ewma = self._arrival_rate.get(model_id)
            ewma = rate if previous_ewma is None else (
                alpha * rate + (1.0 - alpha) * previous_ewma
            )
            self._arrival_rate[model_id] = ewma

            previous_raw = self._last_raw_rate.get(model_id)
            slope = (
                0.0 if previous_raw is None or elapsed is None
                else (rate - previous_raw) / elapsed
            )
            self._last_raw_rate[model_id] = rate
            self._last_trend[model_id] = slope
            self._samples[model_id] += 1

            projected_rate = max(
                0.0,
                ewma + self.config.trend_weight * slope * horizon,
            )
            demand = (
                projected_rate
                + queued_by_model.get(model_id, 0) / horizon
            )
            forecasts.append(ModelDemandForecast(
                model_id=model_id,
                demand_units=demand,
                issued_at_s=float(timestamp_s),
                target_at_s=float(timestamp_s) + horizon,
            ))

        self._last_observation_time_s = float(timestamp_s)
        return tuple(forecasts)
