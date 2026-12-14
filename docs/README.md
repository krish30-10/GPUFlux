# GPUFlux documentation index

## Start here

- [Problem statement](problem_statement.md) — research motivation and scope.
- [Research plan](research_plan.md) — phases, evaluation boundaries, and integrity checklist.
- [Architecture](architecture.md) — implemented simulator and telemetry components.
- [Consolidated architecture](consolidated_architecture.md) — validated final Alibaba evaluation path and subsystem boundaries.
- [Experiment tracks and evidence boundaries](experiment_tracks.md) — what can and cannot be combined.
- [Final 2026 research report](final_2026_research_report.md) — results, assumptions, and limitations.
- [Final 2026 validation protocol](final_2026_validation_protocol.md) — reproduction procedure.
- [Alibaba research evidence](alibaba_research_evidence.md) — forecast and policy replay evidence.
- [Research paper draft](gpuflux_research_paper_draft.md) — working manuscript; not a peer-reviewed publication.

## GenTD26 GPU-P95 implementation

- [GenTD26 implementation and run guide](../research/gentd26/README.md) — data inputs, reconstruction, V2 runner, outputs, and limitations.
- [GenTD26 notebook recovery and source map](gentd26_notebook_recovery.md) — original notebook inventory, source-cell map, static validation, known errors, and migration requirements.

## Protocols by topic

### Forecasting and temporal validation
- [Forecast runner](forecast_runner_protocol.md)
- [Forecast margin](forecast_margin_protocol.md)
- [Adaptive margin](adaptive_margin_protocol.md)
- [Independent validation](independent_validation_protocol.md)

### Telemetry replay and policy evaluation
- [Alibaba telemetry replay](alibaba_telemetry_replay.md)
- [Telemetry margin](telemetry_margin_protocol.md)
- [Telemetry-policy bridge](telemetry_policy_bridge_protocol.md)
- [Causal telemetry replay](causal_telemetry_replay_protocol.md)
- [Capacity frontier](capacity_frontier_protocol.md)

### Placement, migration, and resource constraints
- [Memory scheduler](memory_scheduler_protocol.md)
- [Multi-model placement](multi_model_placement_protocol.md)
- [Migration placement](migration_placement_protocol.md)
- [Migration robustness](migration_robustness_protocol.md)
- [Temporal placement](temporal_placement_protocol.md)
- [Deadline reservation](deadline_reservation_protocol.md)
- [Delay-aware selective placement](delay_aware_selective_placement_protocol.md)

### Risk and uncertainty
- [Risk-aware placement](risk_aware_placement_protocol.md)
- [Risk-calibrated policy](risk_calibrated_policy_protocol.md)
- [Selective risk-aware placement](selective_risk_aware_placement_protocol.md)
- [Uncertainty-aware placement](uncertainty_aware_placement_protocol.md)
- [Calibration repair and robust fallback](calibration_repair_robust_fallback_protocol.md)
- [False-positive-aware policy](false_positive_aware_policy_protocol.md)
- [Cross-GPU policy transfer](cross_gpu_policy_transfer_protocol.md)

## Reproducible entry points

- `experiments/run_forecasts.py`
- `experiments/evaluate_final_2026_validation.py`
- `experiments/audit_final_2026_outputs.py`
- `experiments/consolidate_research_evidence.py`
- `experiments/gentd26/reconstruct_workload.py`
- `experiments/gentd26/run_v2.py`

Each protocol should be read alongside its corresponding experiment script and tests. Historical protocols are retained as an audit trail; their presence does not imply that every proposed experiment is part of the final Alibaba result.
