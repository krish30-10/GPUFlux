"""Per-model online demand estimation from request and queue observations.

The estimator is intentionally independent of the telemetry replay dataset:
callers provide real per-model arrival counts and queue depths from their
serving layer. Rates are requests/second, so ModelProfile capacity values
must be calibrated in requests/second as well.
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

    def __post_init__(self) -> None:
        if not isfinite(self.observation_window_seconds) or self.observation_window_seconds <= 0:
            raise ValueError("observation_window_seconds must be positive and finite")
        if not isfinite(self.forecast_horizon_seconds) or self.forecast_horizon_seconds <= 0:
            raise ValueError("forecast_horizon_seconds must be positive and finite")
        if not isfinite(self.ewma_alpha) or not 0 < self.ewma_alpha <= 1:
            raise ValueError("ewma_alpha must be in (0, 1]")


class ModelDemandForecaster:
    """EWMA arrival-rate forecaster with explicit backlog pressure.

    Each observe() call represents one completed, fixed-duration observation
    window. The forecast demand is:
        EWMA(arrivals / window_seconds) + queued_requests / horizon_seconds

    This estimates the request service rate needed to absorb expected arrivals
    and clear the observed backlog over the forecast horizon. It is not a
    learned workload model and does not infer GPU capacity.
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
        self._samples: dict[str, int] = {model_id: 0 for model_id in ids}
        self._last_observation_time_s: float | None = None

    @property
    def samples_by_model(self) -> Mapping[str, int]:
        return dict(self._samples)

    def observe(
        self,
        *,
        timestamp_s: float,
        arrivals_by_model: Mapping[str, int],
        queued_by_model: Mapping[str, int],
    ) -> tuple[ModelDemandForecast, ...]:
        if not isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be nonnegative and finite")
        if self._last_observation_time_s is not None and timestamp_s <= self._last_observation_time_s:
            raise ValueError("observation timestamps must be strictly increasing")

        unknown = (set(arrivals_by_model) | set(queued_by_model)) - set(self.model_ids)
        if unknown:
            raise ValueError(f"Unknown models in observation: {sorted(unknown)}")

        observed_rates: dict[str, float] = {}
        for model_id in self.model_ids:
            arrivals = arrivals_by_model.get(model_id, 0)
            queued = queued_by_model.get(model_id, 0)
            if not isinstance(arrivals, int) or isinstance(arrivals, bool) or arrivals < 0:
                raise ValueError(f"{model_id}: arrivals must be a nonnegative integer")
            if not isinstance(queued, int) or isinstance(queued, bool) or queued < 0:
                raise ValueError(f"{model_id}: queued count must be a nonnegative integer")
            observed_rates[model_id] = arrivals / self.config.observation_window_seconds

        alpha = self.config.ewma_alpha
        for model_id, rate in observed_rates.items():
            previous = self._arrival_rate.get(model_id)
            self._arrival_rate[model_id] = rate if previous is None else (
                alpha * rate + (1.0 - alpha) * previous
            )
            self._samples[model_id] += 1

        self._last_observation_time_s = float(timestamp_s)
        target_time = timestamp_s + self.config.forecast_horizon_seconds
        return tuple(
            ModelDemandForecast(
                model_id=model_id,
                demand_units=(
                    self._arrival_rate[model_id]
                    + queued_by_model.get(model_id, 0)
                    / self.config.forecast_horizon_seconds
                ),
                issued_at_s=float(timestamp_s),
                target_at_s=target_time,
            )
            for model_id in self.model_ids
        )
