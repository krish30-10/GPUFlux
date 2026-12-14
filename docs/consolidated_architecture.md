# GPUFlux Research Prototype — Consolidated Architecture

## Validated end-to-end path

```text
Alibaba MaaS 2026 raw trace (5-minute source)
        |
        v
Prepared hourly aligned telemetry (168 hours, 3 GPU types)
        |
        +------------------------------+
        |                              |
        v                              v
Forecast runner                  Temporal split manifest
(seasonal + expanding ridge)     (train / embargo / validation / test)
        |                              |
        v                              |
Validation model selection            |
        |                              |
        v                              |
Validation-only safety-margin calibration
        |
        v
One-hour-ahead adjusted forecast
        |
        +------------------------------+
        |
        v
Capacity policy replay
  | static | reactive | predictive |
        |
        v
Counterfactual capacity / pressure proxy metrics
        |
        v
CSV outputs + final research report
```

## Code ownership

| Layer | Main implementation | Responsibility |
|---|---|---|
| Forecasting | `src/gpuflux/forecast_runner.py` | Seasonal persistence and expanding-history ridge predictions with issue/target timestamps |
| Temporal protocol | `src/gpuflux/temporal_validation.py` | Group-consistent chronological split and forecast provenance checks |
| Calibration | `src/gpuflux/telemetry_margin.py` | Validation-only multiplicative safety margin and held-out forecast metrics |
| Policy | `src/gpuflux/policies.py` | Static, reactive and predictive allocation decisions |
| Replay metrics | `src/gpuflux/policy_evaluation.py` | GPU-hours proxy, target-pressure proxy, capacity-pressure proxy and scaling events |
| Final experiment | `src/gpuflux/final_2026_validation.py` | Orchestrates the above components for the Alibaba 2026 held-out replay |
| Runner | `experiments/evaluate_final_2026_validation.py` | Kaggle/CLI interface and CSV export |

## Separate experimental subsystems

The repository's multi-model placement, temporal placement, migration, migration robustness, deadline reservation, and related modules are research components with their own tests and experiments. They are not currently invoked by the final 2026 aggregate capacity-policy runner. Do not draw an architecture diagram implying that the final Alibaba result validates those components jointly.

## Evidence boundary

The validated path uses aggregate hourly SM utilization and a reference GPU count. It assumes compute pressure scales linearly with the reference allocation. It does not simulate request queues or model execution, nor does it observe the outcome of actually changing GPU count.

Therefore the output is a counterfactual capacity proxy. It is not a measured physical allocation saving, serving-performance improvement, or SLO result.
