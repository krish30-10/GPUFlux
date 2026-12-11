# GPUFlux

**Predictive, workload-aware orchestration for efficient multi-model LLM inference.**

GPUFlux is an academic systems project exploring whether predictive, resource-aware scheduling can improve the efficiency of multi-model LLM inference under dynamic workloads while respecting latency requirements.

> **Project status:** Research and prototype setup. Performance improvements have not yet been measured or claimed.

## Motivation

LLM inference workloads change over time. Models differ in their compute and memory requirements, while demand can fluctuate across models. Static or purely reactive allocation may lead to idle capacity, resource contention, queueing delays, or unnecessary model loading and unloading.

GPUFlux will investigate a practical orchestration approach that uses workload observations and demand estimates to inform model placement and scheduling decisions.

## Research question

**Can predictive, resource-aware scheduling improve the efficiency of multi-model LLM inference under dynamic workloads while maintaining latency requirements?**

## Planned approach

1. **Workload analysis** — inspect public inference-cluster traces and identify usable workload and resource signals.
2. **Workload simulation** — build a configurable simulator for model demand, GPU capacity, queues, and scheduling policies.
3. **Baselines** — implement static and reactive scheduling policies.
4. **Predictive scheduling** — use workload forecasts to inform resource allocation and model placement.
5. **Evaluation** — compare policies using throughput, tail latency, resource utilisation, queueing, model-loading overhead, and SLO violations.
6. **Limited serving validation** — where hardware access permits, validate selected assumptions with a small real inference deployment.

The simulator will distinguish trace-derived observations from synthetic request arrivals or queue behaviour. Synthetic inputs will be labelled as such rather than presented as measurements from the source cluster.

## Initial architecture

- **Trace and workload layer:** public traces plus explicitly labelled synthetic workload generation.
- **Monitoring and profiling:** workload intensity, model requirements, resource availability, and observed execution metrics.
- **Prediction layer:** short-horizon demand estimation.
- **Scheduling layer:** resource-aware model placement and request scheduling, evaluated against baselines.
- **Execution layer:** simulator first; optional limited real serving integration later.
- **Evaluation layer:** reproducible experiments and comparative metrics.

## Dataset and foundational reading

The initial measurement-study reference is:

- *Model-as-a-Service in the Wild: Characterizing Production LLM Inference Clusters at Scale*, ACM SIGOPS ATC 2026.
- Paper: https://doi.org/10.1145/3828523.3857044
- Dataset repository: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas
- Dataset download guide: https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2026-maas/docs/data_download.md

The trace schema, data availability, and limitations will be verified during dataset exploration before the implementation depends on particular fields. Large raw data files will not be committed to this repository.

## Planned evaluation metrics

- Throughput
- Median and P95 request latency
- Queue waiting time
- GPU compute and memory utilisation (where available)
- SLO violation rate
- Model loading and unloading overhead
- Estimated resource cost, with assumptions documented

These are evaluation targets, not achieved results. Improvements in one metric may involve trade-offs in another.

## Repository layout

```text
GPUFlux/
├── docs/              # Problem definition, research plan, and design notes
├── notebooks/         # Trace exploration and experiment notebooks
├── data/
│   ├── raw/           # Local only; excluded from Git
│   └── processed/     # Reproducible derived data, subject to data terms
├── src/
│   ├── workload/      # Trace ingestion and workload generation
│   ├── simulator/     # GPU and inference workload simulation
│   ├── prediction/    # Demand forecasting
│   ├── scheduler/     # Baselines and proposed scheduling policy
│   ├── orchestration/ # Execution and serving integration
│   └── evaluation/    # Metrics and experiment runners
├── tests/
├── configs/
├── experiments/
└── requirements.txt
```

## Development principles

- Establish baselines before claiming an improvement.
- Keep trace-derived data separate from synthetic workload assumptions.
- Make experiments reproducible through versioned configurations and recorded seeds.
- Start with a simulator; add real serving infrastructure only when it answers a research question.
- Avoid committing large datasets, model weights, credentials, or generated artifacts.

## Current status

- [x] Repository initialized and research plan documented
- [x] Inspect the Alibaba MAAS trace schema and selected application metrics
- [x] Build initial trace-based KV-cache allocation experiments
- [x] Implement reusable discrete-event simulator core
- [x] Implement warm-replica and online threshold scale-up runners
- [x] Add initial simulator unit and end-to-end tests
- [ ] Validate the extracted package by rerunning tests and notebook comparisons
- [ ] Integrate demand forecasting into GPU replica scheduling
- [ ] Evaluate predictive scheduling against static and reactive baselines
- [ ] Add trace adapters and broader workload scenarios
- [ ] Conduct limited real-serving validation, if feasible

The reusable simulator extraction is currently on the
`implementation/simulator-core` branch. The original Kaggle notebook and
uploaded experiment artifacts remain in `handoff/` as the experiment record.
The current scale-up runner is reactive and threshold-based; forecasting is
not yet integrated into that decision.

## Scope note

GPUFlux is not intended to reproduce a production GPU cluster or build a complete commercial model-serving platform. The initial goal is a research-backed, experimentally evaluated prototype with a clear distinction between simulation and real deployment.

## License

No license has been selected yet. Until one is added, all rights are reserved by default; do not assume the repository is open for reuse.
