"""Bridge Step 16 rolling forecasts to the capacity-proxy policy evaluator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .policies import PolicyConfig
from .policy_evaluation import evaluate_policy_replay


PREDICTION_COLUMNS = {
    "seasonal": "seasonal_pred",
    "univariate": "ridge_base_pred",
    "application_aware": "ridge_app_pred",
}


def evaluate_step16(
    aligned: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    config: PolicyConfig,
    model: str = "application_aware",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate one GPU type at a time, with one pre-evaluation warmup step.

    Forecast issue time is assigned to the previous aligned observation.
    The first evaluated forecast is thus valid at the warmup step. The warmup
    allocation is not counted in the evaluation summaries. Model selection
    must be prespecified; choosing the best model on these same 120 hours
    produces an optimistic, exploratory comparison.
    """
    if model not in PREDICTION_COLUMNS:
        raise ValueError(f"Unknown model {model!r}")
    required_a = {"gpu_type", "time_s", "mean_sm_util"}
    required_p = {"gpu_type", "target", "time_s_or_hour", "actual",
                  PREDICTION_COLUMNS[model]}
    if required_a - set(aligned) or required_p - set(predictions):
        raise ValueError("Missing required aligned or Step 16 columns")

    selected = predictions.loc[predictions["target"] == "mean_sm_util"].copy()
    if selected.empty:
        raise ValueError("No SM forecasts found")
    details, summaries = [], []
    for gpu, forecast_rows in selected.groupby("gpu_type", sort=True):
        history = aligned.loc[aligned["gpu_type"] == gpu,
                              ["time_s", "mean_sm_util"]].sort_values("time_s").copy()
        history["time_s"] = pd.to_numeric(history["time_s"])
        history = history.drop_duplicates("time_s", keep=False)
        pred = forecast_rows.copy()
        pred["time_s"] = pd.to_numeric(pred["time_s_or_hour"])
        pred = pred.sort_values("time_s")
        if pred["time_s"].duplicated().any():
            raise ValueError(f"Duplicate Step 16 targets for {gpu}")
        if not set(pred["time_s"]).issubset(set(history["time_s"])):
            raise ValueError(f"Forecast timestamps not aligned for {gpu}")
        if not np.allclose(
            pred["actual"].to_numpy(dtype=float),
            history.set_index("time_s").loc[pred["time_s"], "mean_sm_util"].to_numpy(dtype=float),
            atol=1e-5, rtol=0,
        ):
            raise ValueError(f"Step 16 actuals disagree with aligned data for {gpu}")

        first = float(pred["time_s"].iloc[0])
        earlier = history.loc[history["time_s"] < first]
        if earlier.empty:
            raise ValueError("Missing pre-evaluation warmup observation")
        warmup = earlier.iloc[-1]
        evaluation = history.loc[history["time_s"].isin(pred["time_s"])].copy()
        expected = pd.concat([warmup.to_frame().T, evaluation], ignore_index=True)
        if len(expected) != len(pred) + 1:
            raise ValueError("Missing aligned evaluation observations")
        interval = float(expected["time_s"].iloc[1] - expected["time_s"].iloc[0])
        if not np.allclose(np.diff(expected["time_s"]), interval, atol=1e-6, rtol=0):
            raise ValueError("Missing or irregular evaluation hours")

        forecast_frame = pd.DataFrame({
            "time_s": pred["time_s"].to_numpy(dtype=float),
            "issued_time_s": expected["time_s"].iloc[:-1].to_numpy(dtype=float),
            "prediction": np.clip(
                pred[PREDICTION_COLUMNS[model]].to_numpy(dtype=float), 0, 100
            ),
        })
        # Explicitly clip predictions to physical percentage bounds.
        detail, _ = evaluate_policy_replay(expected, forecast_frame, config)
        detail = detail.loc[detail["time_s"] >= first].copy()
        detail["gpu_type"] = gpu
        detail["forecast_model"] = model
        details.append(detail)

        cadence_h = interval / 3600
        for policy, group in detail.groupby("policy", sort=True):
            summaries.append({
                "gpu_type": gpu,
                "forecast_model": model,
                "policy": policy,
                "steps": len(group),
                "mean_allocated_gpus_proxy": group["allocated_gpus"].mean(),
                "allocated_gpu_hours_proxy": group["allocated_gpus"].sum() * cadence_h,
                "steps_above_target_proxy": int(group["above_target_proxy"].sum()),
                "steps_above_physical_capacity_proxy": int(group["above_physical_capacity_proxy"].sum()),
                "completed_scaling_events": int((group["event"] == "scale_completed").sum()),
            })

    summary = pd.DataFrame(summaries)
    baseline = summary.loc[summary.policy == "static"].set_index("gpu_type")["allocated_gpu_hours_proxy"]
    summary["capacity_time_change_vs_static_pct"] = [
        100 * (row.allocated_gpu_hours_proxy / baseline.loc[row.gpu_type] - 1)
        for row in summary.itertuples()
    ]
    return pd.concat(details, ignore_index=True), summary
