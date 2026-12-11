# Source code

The reusable simulator implementation is now in `src/gpuflux/`.

- `gpuflux/config.py` — simulation configuration and workload specifications.
- `gpuflux/experiments.py` — named, validated static and reactive policy configurations.
- `gpuflux/models.py` — inference request model.
- `gpuflux/events.py` — discrete-event engine.
- `gpuflux/cluster.py` — GPU device, cluster and LRU model residency.
- `gpuflux/queues.py` — per-model FIFO queues.
- `gpuflux/scheduler.py` — static, reactive and resident-replica policies.
- `gpuflux/workloads.py` — synthetic workload and burst generation.
- `gpuflux/runner.py` — warm-replica and online threshold scale-up runners.

The named experiment set currently includes a six-GPU static baseline, a
nine-GPU static reference, and a six-to-nine-GPU reactive threshold policy.
Forecasting, trace ingestion, predictive scheduling, serving integration and
expanded evaluation remain follow-on work.

See [architecture](../docs/architecture.md) for the component flow and
modelling assumptions.
