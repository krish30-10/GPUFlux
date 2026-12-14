# Milestone 24: Synthetic memory-aware scheduling scaffold

This module is a **controlled synthetic simulator**, not a trace-identified
inference-serving system. Each active GPU hosts one replica of one model.
A replica consumes `model_memory_gib` and serves up to
`compute_per_gpu` abstract compute-demand units per step.
Model size must fit on a single GPU. Provisioning and model loading incur
sequential integer-step delays. No request latency, queueing, energy, real
model-placement or SLO outcomes are estimated.

`DemandStep.forecast_next` represents information available at the end of
the current step and predicts only the next step. Reactive control uses
observed demand; predictive control uses this one-step forecast.
The memory-aware variant conservatively avoids speculative downscaling when
startup latency exceeds the forecast horizon. All four policies face the same
capacity and residency constraints.

The simulation deliberately **does not yet implement multi-model bin packing,
migration, contention, forecasting uncertainty, or measured model-loading
costs**. The memory-aware heuristic is a scaffold and is not evidence of a
novel or superior scheduling policy. Future milestones should add per-model
placement, explicitly feasible migration actions, stronger reactive baselines,
and scenario sensitivity analyses. Do not translate synthetic shortfall into
real Alibaba latency or savings.
