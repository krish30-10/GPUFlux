"""Final held-out Alibaba MaaS 2026 capacity-proxy validation.

This runner freezes the existing forecasting and policy components and compares
static, reactive, and predictive capacity policies on one common held-out
hourly trace window. Results are counterfactual capacity proxies, not physical
GPU savings or request-level service outcomes.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .forecast_runner import generate_forecasts
from .policies import Forecast, Observation, PolicyConfig
from .policy_evaluation import evaluate_policy_replay
from .temporal_validation import TemporalSplit, build_split_manifest
from .telemetry_margin import calibrate_telemetry_margins, summarize_telemetry_margin_test


def evaluate_final_2026_trace(
    aligned: pd.DataFrame,
    *,
    split: TemporalSplit = TemporalSplit(96, 120, 168, 1),
    first_target_hour: int = 48,
    target_sm_fraction: float = 0.65,
    scale_up_delay_steps: int = 1,
    scale_down_delay_steps: int = 1,
    cooldown_steps: int = 1,
    coverage: float = 0.90,
    minimum_calibration_rows: int = 8,
    prediction_floor: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the frozen policy comparison on each GPU type's untouched test tail.

    The reference GPU count is the ceiling of the maximum observed allocation
    in train+validation only. Static, reactive, and predictive policies share
    that reference and the exact same test timestamps. The selected forecast
    model is the lowest-MAE model on validation; its multiplicative margin is
    calibrated on validation and then frozen for test.

    Returns (policy_detail, policy_summary, forecast_summary, split_manifest).
    """
    required = {
        "gpu_type", "time_s", "mean_sm_util", "qps_norm", "allocated_gpu"
    }
    missing = required - set(aligned.columns)
    if missing:
        raise ValueError(f"aligned is missing columns: {sorted(missing)}")
    if aligned.empty:
        raise ValueError("aligned telemetry must not be empty")
    if not np.isfinite(aligned[list(required - {"gpu_type"})].to_numpy(float)).all():
        raise ValueError("numeric aligned telemetry columns must be finite")
    if (aligned.allocated_gpu <= 0).any():
        raise ValueError("allocated_gpu must be positive")
    if ((aligned.mean_sm_util < 0) | (aligned.mean_sm_util > 100)).any():
        raise ValueError("mean_sm_util must be in [0, 100]")
    if not math.isfinite(target_sm_fraction) or not 0 < target_sm_fraction <= 1:
        raise ValueError("target_sm_fraction must be in (0, 1]")
    if any(not isinstance(v, int) or v < 0 for v in (
        scale_up_delay_steps, scale_down_delay_steps, cooldown_steps
    )):
        raise ValueError("Policy delays and cooldown must be nonnegative integers")

    aligned = aligned.copy()
    aligned["time_s"] = pd.to_numeric(aligned.time_s, errors="raise")
    aligned = aligned.sort_values(["gpu_type", "time_s"]).reset_index(drop=True)
    manifest = build_split_manifest(aligned, split)
    forecasts = generate_forecasts(aligned, first_target_hour=first_target_hour)
    forecast_manifest = manifest.rename(columns={"time_s": "target_time_s"})
    forecasts = forecasts.merge(
        forecast_manifest[["gpu_type", "target_time_s", "partition"]],
        on=["gpu_type", "target_time_s"], how="left", validate="one_to_one"
    )
    if forecasts.partition.isna().any():
        raise ValueError("Generated forecasts do not map to the temporal manifest")

    model_columns = ("seasonal_pred", "ridge_base_pred", "ridge_app_pred")
    validation_rows = forecasts[forecasts.partition == "validation"]
    if validation_rows.empty:
        raise ValueError("No validation forecasts available for model selection")
    selected_models = {}
    for gpu, group in validation_rows.groupby("gpu_type", sort=True):
        errors = {
            column: float(np.mean(np.abs(group.actual.to_numpy(float) -
                                         group[column].to_numpy(float))))
            for column in model_columns
        }
        selected_models[gpu] = min(model_columns, key=lambda column: (errors[column], column))

    eligible_forecasts = forecasts[
        forecasts.partition.isin(["validation", "test"])
    ].drop(columns=["partition"])
    calibration, all_test_detail = calibrate_telemetry_margins(
        eligible_forecasts, manifest,
        forecast_columns=model_columns,
        coverage=coverage,
        minimum_calibration_rows=minimum_calibration_rows,
        prediction_floor=prediction_floor,
    )
    forecast_summary = summarize_telemetry_margin_test(all_test_detail)
    calibration["selected_for_policy"] = calibration.apply(
        lambda row: row.forecast_model == selected_models[row.gpu_type], axis=1
    )
    detail_rows, summary_rows = [], []
    cadence_hours = 1.0

    for gpu, selected_model in selected_models.items():
        group = aligned[aligned.gpu_type == gpu].sort_values("time_s")
        gpu_manifest = manifest[manifest.gpu_type == gpu]
        calibration_window = group.merge(
            gpu_manifest[["time_s", "partition"]], on="time_s",
            how="left", validate="one_to_one"
        )
        reference_rows = calibration_window[
            calibration_window.partition.isin(["train", "validation"])
        ]
        reference_gpus = int(math.ceil(float(reference_rows.allocated_gpu.max())))
        if reference_gpus < 1:
            raise ValueError(f"{gpu}: could not derive positive reference GPU count")

        test_observed = calibration_window[
            calibration_window.partition == "test"
        ][["time_s", "mean_sm_util"]].copy()
        if len(test_observed) < 2:
            raise ValueError(f"{gpu}: at least two held-out test observations are required")
        selected_test = all_test_detail[
            (all_test_detail.gpu_type == gpu)
            & (all_test_detail.forecast_model == selected_model)
        ].copy()
        selected_test = selected_test.sort_values("target_time_s")
        if len(selected_test) != len(test_observed):
            raise ValueError(
                f"{gpu}: test forecasts ({len(selected_test)}) do not match "
                f"test observations ({len(test_observed)})"
            )
        if not np.array_equal(
            selected_test.target_time_s.to_numpy(float),
            test_observed.time_s.to_numpy(float),
        ):
            raise ValueError(f"{gpu}: forecast and observation test timestamps differ")

        cfg = PolicyConfig(
            min_gpus=1,
            max_gpus=reference_gpus,
            reference_gpus=reference_gpus,
            target_sm_fraction=target_sm_fraction,
            scale_up_delay_steps=scale_up_delay_steps,
            scale_down_delay_steps=scale_down_delay_steps,
            cooldown_steps=cooldown_steps,
        )
        observations = [
            Observation(float(t), float(sm))
            for t, sm in test_observed.itertuples(index=False, name=None)
        ]
        predictive_forecasts = [
            Forecast(float(row.target_time_s), float(row.issued_time_s),
                     float(row.adjusted_prediction))
            for row in selected_test.itertuples(index=False)
        ]
        detail, summary = evaluate_policy_replay(
            test_observed,
            pd.DataFrame({
                "target_time_s": selected_test.target_time_s.to_numpy(float),
                "issued_time_s": selected_test.issued_time_s.to_numpy(float),
                "prediction": selected_test.adjusted_prediction.to_numpy(float),
            }),
            cfg,
            time_col="time_s",
            sm_col="mean_sm_util",
            prediction_col="prediction",
            issued_col="issued_time_s",
            target_col="target_time_s",
        )
        detail = detail.merge(
            calibration_window[calibration_window.partition == "test"][
                ["time_s", "allocated_gpu"] +
                (["mean_gpu_mem"] if "mean_gpu_mem" in calibration_window else [])
            ].rename(columns={"time_s": "target_time_s",
                              "allocated_gpu": "observed_allocated_gpus",
                              "mean_gpu_mem": "observed_memory_util_pct"}),
            on="target_time_s", how="left", validate="many_to_one"
        )
        detail["gpu_type"] = gpu
        detail["selected_forecast_model"] = selected_model
        detail["reference_gpus_from_train_validation"] = reference_gpus
        detail["target_sm_fraction"] = target_sm_fraction
        detail["capacity_metric_kind"] = "counterfactual_capacity_proxy"
        if "observed_memory_util_pct" in detail:
            detail["memory_guardrail_triggered"] = (
                detail.observed_memory_util_pct >= 95.0
            )
            detail["memory_guardrail_used_for_decision"] = False
        observed_gpu_hours = float(
            calibration_window.loc[
                calibration_window.partition == "test", "allocated_gpu"
            ].sum() * cadence_hours
        )
        for row in summary.to_dict("records"):
            row.update({
                "gpu_type": gpu,
                "selected_forecast_model": selected_model,
                "reference_gpus_from_train_validation": reference_gpus,
                "test_observations": len(test_observed),
                "observed_allocated_gpu_hours": observed_gpu_hours,
                "capacity_metric_kind": "counterfactual_capacity_proxy",
                "request_latency_measured": False,
                "request_throughput_measured": False,
                "physical_gpu_savings_measured": False,
            })
            summary_rows.append(row)
        detail_rows.append(detail)

    return (
        pd.concat(detail_rows, ignore_index=True),
        pd.DataFrame(summary_rows).sort_values(["gpu_type", "policy"]).reset_index(drop=True),
        forecast_summary,
        calibration.sort_values(["gpu_type", "forecast_model"]).reset_index(drop=True),
        manifest,
    )
