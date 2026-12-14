# GenTD26 GPU-P95 research track

This directory is reserved for the separate Kaggle GenTD26 GPU-P95 forecasting and predictive-provisioning experiments. It is intentionally separate from the Alibaba aggregate-telemetry replay and the synthetic request-driven simulator.

## Preservation status

The original GenTD26 work remains in the Kaggle environment. The available conversation records identify these experiment stages and outputs:

- V1 scheduling baseline and policy results.
- V2 hybrid forecasting and scheduling.
- V2.1 corrected adaptive predictive scheduler.
- V2.2 uncertainty-aware provisioning.
- V2.3 experiment outputs (inventory is still required to identify exact files).
- V2.4 robustness analysis with 36 configurations and 2,000 bootstrap repetitions.
- V2.6 final statistical validation with 36 comparisons and 5,000 non-circular moving-block bootstrap repetitions, Holm correction.
- Final consolidation outputs, including `final_artifact_manifest.csv`, `final_holdout_comparison.csv`, `final_statistical_inference.csv`, `final_three_way_comparison.csv`, `final_v22_ranked_configurations.csv`, and `gpuflux_research_summary.json`.

Previously reported Kaggle paths include:

- `/kaggle/working/GPUFlux/GenTD26/`
- `/kaggle/working/GPUFlux/GenTD26/final_workload/genTD26_validated_workload.csv`
- `/kaggle/working/GPUFlux/GenTD26/final_workload/genTD26_demand_trace.csv`
- `/kaggle/working/GPUFlux/GenTD26/workload_reconstruction/`
- `/kaggle/working/GPUFlux/GenTD26/final_consolidation/`
- Backup dataset mount: `/kaggle/input/datasets/krishsri3010/gpuflux-dec-2026-backup/`

These paths and artifact names are leads from prior experiment logs, not confirmation that every file is currently present. The exact source notebooks/scripts, inputs, hashes, and full artifact inventory must be verified from the live Kaggle filesystem before migration.

## Inventory before migration

Run `tools/kaggle_inventory.py` inside the Kaggle notebook environment. It scans the working project, any `GPUFlux_source` working copy, and the named backup dataset mount. It writes:

- `/kaggle/working/gpuflux_kaggle_inventory/file_manifest.csv`
- `/kaggle/working/gpuflux_kaggle_inventory/file_manifest.json`

The inventory is read-only. It records file paths, sizes, timestamps, categories, and SHA-256 hashes for files up to 512 MiB. It does not move, rename, delete, or edit source files.

Upload the two manifest files (or the containing folder as a Kaggle output) for review before copying any research artifacts into this repository.

## Migration rules

1. Preserve the original Kaggle notebook(s) and scripts unchanged.
2. Identify the canonical source notebook/script and exact dependency/configuration set for each version.
3. Preserve V1, V2, V2.1, V2.2, V2.3, V2.4, V2.6, and final consolidation as distinct experiment records where source/evidence exists; do not infer missing V2.5 or V2.6.1 artifacts.
4. Keep raw or licensed datasets out of Git unless redistribution permission and size are confirmed. Record provenance, schema, filters, time bins, and checksums instead.
5. Exclude empty, duplicate, temporary, cache, and generated files unless they are required to reproduce a published result.
6. Retain CSV/JSON result artifacts with their generating code, configuration, and a manifest linking each output to its experiment.
7. Do not claim production GPU savings, measured serving latency, or real-world SLO improvements from offline replay unless those quantities were directly measured.

## Current status

**Inventory preparation only.** No Kaggle data or GenTD26 experiment code has yet been copied into this repository. This avoids creating an incomplete or misleading migration.
