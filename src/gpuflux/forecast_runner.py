"""One-hour-ahead, expanding-history forecasting with explicit provenance.

Features for target hour t use only completed hour t-1. Each fit uses
target labels strictly before t. No test-derived hyperparameter tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_forecasts(
    aligned: pd.DataFrame, *,
    first_target_hour: int = 48,
    ridge_alpha: float = 1.0,
) -> pd.DataFrame:
    """Return seasonal, univariate and application-aware predictions.

    Assumes hourly aggregates are available at the end of their labelled hour.
    issued_time_s is the previous observation's timestamp, a *modelled*
    issuance schedule, not a timestamp measured from a production runner.
    """
    required = {"gpu_type", "time_s", "mean_sm_util", "qps_norm"}
    if required - set(aligned):
        raise ValueError(f"Missing columns: {sorted(required - set(aligned))}")
    if first_target_hour < 3 or ridge_alpha <= 0:
        raise ValueError("Require first_target_hour >= 3 and ridge_alpha > 0")
    from sklearn.linear_model import Ridge

    output = []
    for gpu, raw in aligned.groupby("gpu_type", sort=True):
        group = raw.sort_values("time_s").reset_index(drop=True)
        if group[["time_s", "mean_sm_util", "qps_norm"]].isna().any().any():
            raise ValueError(f"{gpu}: missing hourly observations")
        times = group["time_s"].to_numpy(dtype=float)
        if len(times) <= first_target_hour:
            raise ValueError(f"{gpu}: insufficient observations")
        if len(np.unique(times)) != len(times) or not np.allclose(
            np.diff(times), 3600, atol=1e-6, rtol=0
        ):
            raise ValueError(f"{gpu}: timestamps must be unique and hourly")
        sm = group["mean_sm_util"].to_numpy(dtype=float)
        qps = group["qps_norm"].to_numpy(dtype=float)
        if not (np.isfinite(sm).all() and np.isfinite(qps).all()):
            raise ValueError(f"{gpu}: non-finite features")
        if ((sm < 0) | (sm > 100)).any():
            raise ValueError(f"{gpu}: SM percentages outside [0,100]")

        # For every target index k >= 1, features are from k-1.
        base_x = sm[:-1].reshape(-1, 1)
        app_x = np.column_stack([sm[:-1], qps[:-1]])
        y = sm[1:]
        for t in range(first_target_hour, len(group)):
            # Targets 1..t-1; never fit on target t or later.
            train_end = t - 1
            base = Ridge(alpha=ridge_alpha).fit(
                base_x[:train_end], y[:train_end]
            )
            app = Ridge(alpha=ridge_alpha).fit(
                app_x[:train_end], y[:train_end]
            )
            output.append({
                "gpu_type": gpu,
                "target": "mean_sm_util",
                "hour_index": t,
                "time_s_or_hour": times[t],
                "target_time_s": times[t],
                "issued_time_s": times[t - 1],
                "training_cutoff_time_s": times[t - 1],
                "training_observations": train_end,
                "actual": sm[t],
                "seasonal_pred": sm[t - 1],
                "ridge_base_pred": float(np.clip(base.predict(base_x[t - 1:t])[0], 0, 100)),
                "ridge_app_pred": float(np.clip(app.predict(app_x[t - 1:t])[0], 0, 100)),
                "ridge_alpha": ridge_alpha,
            })
    return pd.DataFrame(output)
