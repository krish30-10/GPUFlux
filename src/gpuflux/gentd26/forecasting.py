"""Forecast construction and strictly past-only adaptive bias correction."""
from collections import deque
import numpy as np
import pandas as pd

def build_hybrid_forecast(frame: pd.DataFrame, ewma_column="p95_ewma",
                          gpuflux_column="p95_gpuflux_predictive",
                          ewma_weight=0.5, gpuflux_weight=0.5):
    """Build the notebook's weighted EWMA/GPUFlux forecast."""
    if not np.isclose(ewma_weight + gpuflux_weight, 1.0):
        raise ValueError("Forecast weights must sum to 1")
    missing = {ewma_column, gpuflux_column}.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing forecast columns: {sorted(missing)}")
    values = frame[[ewma_column, gpuflux_column]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Forecast inputs must be finite")
    return ewma_weight * values[:, 0] + gpuflux_weight * values[:, 1]

def adaptive_bias_correction(actual, hybrid, error_window=10, bias_weight=0.5):
    """Use only errors from prior intervals; append current error after forecast."""
    actual, hybrid = np.asarray(actual, float), np.asarray(hybrid, float)
    if actual.ndim != 1 or hybrid.ndim != 1 or actual.shape != hybrid.shape:
        raise ValueError("actual and hybrid must be equal-length 1-D arrays")
    if not np.isfinite(actual).all() or not np.isfinite(hybrid).all():
        raise ValueError("actual and hybrid values must be finite")
    if error_window < 1 or not 0 <= bias_weight <= 1:
        raise ValueError("Invalid error_window or bias_weight")
    corrected = np.empty_like(hybrid)
    history = deque(maxlen=error_window)
    for i, forecast in enumerate(hybrid):
        bias = float(np.mean(history)) if history else 0.0
        corrected[i] = max(0.0, forecast + bias_weight * bias)
        history.append(float(actual[i] - forecast))
    return corrected
