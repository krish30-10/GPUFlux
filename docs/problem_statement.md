# GPUFlux — Problem Statement

## 1. Background

Multi-model LLM inference platforms serve models with different compute, memory, and runtime characteristics. Demand can vary over time and across models. The platform must decide which workloads receive available resources, where models should run, and when capacity or model residency should change.

A static policy may fail to adapt to changing demand. A purely reactive policy may respond only after queues or resource pressure have already increased. These behaviours motivate investigating whether short-horizon workload prediction can improve scheduling decisions.

## 2. Problem

Given a changing workload of inference requests for multiple models and a finite pool of GPU resources, determine how to allocate resources and schedule model workloads so that service latency requirements are respected while improving resource efficiency.

The project will initially study this problem in a controlled simulator informed by public trace observations. It will not assume that the selected trace contains request-level queue state or every model-loading event. Where such information is unavailable, the simulator will use explicit, documented synthetic assumptions.

## 3. Research question

**Can predictive, resource-aware scheduling improve the efficiency of multi-model LLM inference under dynamic workloads while maintaining latency requirements?**

## 4. Objectives

1. Inspect a public LLM inference-cluster dataset and document its schema, coverage, and limitations.
2. Derive representative workload patterns and resource profiles from available trace fields.
3. Build a configurable simulator for multi-model workloads and constrained GPU capacity.
4. Implement static and reactive scheduling baselines.
5. Design a predictive scheduling policy that uses estimated future demand in placement or allocation decisions.
6. Compare policies under identical workloads and resource constraints.
7. Validate selected assumptions with a limited real inference deployment if suitable hardware is available.

## 5. Evaluation

The initial evaluation will consider:

- Throughput
- Median and P95 latency
- Queue waiting time
- GPU compute and memory utilisation, where observable or simulated
- SLO violation rate
- Model loading/unloading overhead
- Estimated resource cost under documented assumptions

No target improvement is asserted in advance. The project will report trade-offs and cases where the proposed policy does not outperform a baseline.

## 6. Scope boundaries

### In scope

- Multi-model inference workload analysis
- Workload forecasting
- Resource-aware scheduling and model placement
- Simulation and comparative evaluation
- Optional small-scale serving validation

### Initially out of scope

- Reproducing a production-scale GPU cluster
- Building a full commercial serving stack
- Training foundation models
- Claiming that synthetic request-level behaviour is directly observed in the source trace
- Assuming that a simulator result proves real-cluster performance

## 7. Foundational reference

*Model-as-a-Service in the Wild: Characterizing Production LLM Inference Clusters at Scale*, ACM SIGOPS ATC 2026.

Paper: https://doi.org/10.1145/3828523.3857044

Dataset: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas
