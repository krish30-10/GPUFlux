# GenTD26 notebook recovery and source map

**Source:** user-provided `gpuflex2 (2).ipynb`  
**Notebook SHA-256:** `d822bd410edcc54b4945f8fd1a28a80b6b2322ed3e44caecc64e14bed6e1fc38`  
**Audit scope:** static inspection of notebook JSON and source; no experiment rerun is claimed.

## Notebook inventory

- 785 cells total: 784 code cells and 1 Markdown cell.
- The GenTD26 pipeline occupies notebook cells **721–772** (52 contiguous code cells).
- The source includes dataset discovery/download, data audit, temporal alignment, canonical workload reconstruction, forecasting, scheduling, comparative evaluation, and final consolidation.
- Cells 773–784 are subsequent recovery/inventory and repository operations, not part of the core GenTD26 experimental pipeline.

## GenTD26 cell map

| Notebook cells | Role |
|---|---|
| 721–724 | GenTD26 dataset inventory, inspection, download and extraction |
| 725–730 | Data audit, temporal alignment, workload reconstruction and validation |
| 731–740 | Final workload/integration datasets and forecast preparation |
| 741–743 | Initial scheduling simulation, telemetry-calibrated capacity investigation and per-container resource analysis |
| 744–755 | Resource calibration, temporal GPU forecasting, artifact discovery and experiment input preparation |
| 756–765 | V2 predictive scheduler, V1/V2 comparisons, scheduler diagnostics and corrections |
| 766–767 | V2.2 uncertainty-aware provisioning and result analysis |
| 768 | V2.3 chronological out-of-sample validation |
| 769 | V2.4 statistical robustness validation |
| 770 | V2.5 bootstrap sensitivity analysis |
| 771 | V2.6 final statistical validation using non-circular moving-block bootstrap and Holm correction |
| 772 | Final research consolidation |

This map follows the actual notebook cell order and labels. It does not infer missing versions or claim every experiment is independently reproducible from the notebook alone.

## Static extraction validation

A preservation package was generated from the uploaded notebook:

- Original notebook copied byte-for-byte into the package.
- Source for cells 721–772 extracted verbatim into individual cell files, retaining original cell indices.
- An ordered aggregate source archive and SHA-256 manifest included.
- All 52 extracted GenTD26 cell sources pass Python AST syntax parsing.
- Two stored error outputs occur within this GenTD26 range: cell 734 (`KeyError: 'total_qps'`) and cell 749 (`TypeError: Object of type int64 is not JSON serializable`). These must be investigated before claiming a clean end-to-end notebook rerun.

Syntax parsing is not runtime validation. The notebook depends on notebook state, Kaggle paths, downloaded Alibaba cluster-trace data, and intermediate artifacts. The extracted cell files are preservation artifacts, not standalone runnable modules.

## Reported research evidence

The user's experiment logs in the project conversation report:
- V1/V2/V2.1 three-way comparisons.
- V2.2 uncertainty scenarios using rolling residual quantiles.
- V2.3 chronological holdout validation.
- V2.6 non-circular moving-block bootstrap with 5,000 repetitions and Holm correction.

These logs are reported results, not independently recomputed results in this repository. The notebook's consolidation cell explicitly checks for a V2.6.1 corrected-inference file and records it as unavailable when absent. **V2.6.1 must remain marked unavailable/not generated.**

## Data and reproducibility requirements

The notebook references source datasets from Alibaba's `cluster-trace-v2026-GenAI` collection and writes to Kaggle paths under `/kaggle/working/GPUFlux/GenTD26`. A reproducible repository workflow must:

1. Make the dataset source, version/revision, file names, and checksums explicit.
2. Store raw data outside Git unless licensing and repository size permit redistribution.
3. Replace hard-coded Kaggle paths with configurable project/data/output roots.
4. Separate data acquisition, preprocessing, forecasting, scheduling, inference, and consolidation into importable modules and command-line experiment runners.
5. Preserve chronological splits and prevent future residuals from entering calibration.
6. Record random seeds, configuration, dependency versions, source commit, and output hashes.
7. Add small synthetic fixtures for CI; do not make CI download the full external dataset.
8. Validate stored intermediate outputs and investigate the two cell errors before publishing a fully reproducible claim.

## Research-track boundary

GenTD26 GPU-P95 predictive provisioning is a separate experiment track from the repository's Alibaba MaaS aggregate telemetry replay, historical KV-cache experiments, and synthetic request-driven simulator. Keep their datasets, metrics, assumptions, and conclusions separate. Do not convert counterfactual replica-hour or capacity-gap metrics into claims about physical GPU savings, production latency, throughput, energy, or SLOs.

## Recovery artifact

The companion archive `gentd26_recovery_package.zip` contains the unchanged original notebook, verbatim source cells 721–772, per-cell hashes, and this extraction's README. It is intended for source preservation and review before modularization.
