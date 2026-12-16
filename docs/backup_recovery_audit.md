# GPUFlux backup recovery audit

**Audit date:** 2026-12-15  
**Scope:** User-provided `gpuflux_source_recovery.zip`, earlier 84-file Kaggle backup inventory, and the current GitHub `main` tree.

## Executive result

The recovered simulator source and tests are already present byte-for-byte in the current GitHub `main` branch. The extracted backup test suite also passes. Re-copying those files would create unnecessary duplicate commits and is not recommended.

The recovered bundle does **not** contain the later GenTD26 V1–V2.6 experiment tree. Those results remain documented in prior experiment logs, but their executable source and complete output bundle have not been recovered from this backup.

## Verified findings

| Item | Finding |
|---|---|
| Source recovery archive | 55 files; 4,028,359 uncompressed bytes |
| Python package modules | 12 files; exact Git blob SHA matches against current `main` |
| Test modules | 5 files; exact Git blob SHA matches against current `main` |
| Backup tests | `pytest -q`: **26 passed** |
| Original research notebook | `handoff/gpuflex2 (1).ipynb`, 386 cells; already tracked in current `main` |
| Historical handoff artifacts | The CSV, NPZ, PDF, and PNG files included in the recovery archive already have corresponding paths in current `main` |
| Backup Git metadata | Shallow repository, 17 reachable commits, branch `implementation/simulator-core` |
| Current GitHub repository | Separate, non-shallow history; 286 commits were reported by the Kaggle clone; current working clone was clean |
| GenTD26 | No `GenTD26/` directory or V2.1–V2.6 artifacts in the 84-file backup inventory |
| Telemetry data | Approximately 41 MB Parquet file; retained in Kaggle backup, not copied into Git |

### Source and test identity

The following backup files were compared using Git's blob SHA-1 calculation against the file SHAs returned for the corresponding paths on GitHub `main`:

- `src/gpuflux/*.py` (12 modules)
- `tests/*.py` (5 test modules)

All 17 files match exactly. No source replacement is needed.

### Notebook format correction

The file named `Kaggle_notebook/__notebook_source__.ipynb` is **not a Jupyter notebook JSON document**. It is plain, syntactically valid Python source:

- 665,571 bytes
- 26,171 lines
- Contains 134 references matching absolute `/kaggle/working` or `/kaggle/input` paths
- No obvious hard-coded API-key/password/secret assignment matched the basic audit pattern

It should not be opened as an `.ipynb` or treated as a portable, standalone experiment entry point. It appears to be a flattened Kaggle source export. It remains in the original Kaggle backup; it has not been rewritten or copied into the executable package. A portable extraction would require reviewing its sections, inputs, and environment assumptions.

The separate `handoff/gpuflex2 (1).ipynb` is a valid notebook with 386 cells and is already present in the repository's `handoff/` directory.

## Research-track boundaries

The recovered notebook and handoff files document earlier Alibaba-derived KV-cache allocation work, forecasting exploration, synthetic burst stress tests, and the request-driven simulator work. They are not the GenTD26 GPU-P95 experiment line.

The following remain separate:

1. Alibaba MaaS aggregate telemetry replay.
2. Synthetic request-driven discrete-event simulator.
3. Earlier KV-cache allocation notebook and handoff artifacts.
4. GenTD26 GPU-P95 forecasting and predictive-provisioning experiments.

Do not combine their metrics or claim request-level SLO, physical GPU-energy, or real cloud-cost improvements from aggregate telemetry or synthetic simulation.

## Migration decisions

### Already in GitHub — do not duplicate

- Simulator package modules and tests.
- The 386-cell historical notebook.
- The historical handoff CSV/NPZ/PDF/PNG artifacts present in the archive.
- Existing current architecture and experiment documentation.

### Keep outside Git for now

- Raw telemetry Parquet and source datasets, pending data-license and redistribution review.
- Original shallow `.git` directory; do not replace the current repository history with it.
- The flattened 26,171-line Python export until its dependencies, data paths, and reusable sections are reviewed.
- Any files from the GenTD26 track until their actual source and outputs are located and hashed.

### Next recovery requirement

Locate a live Kaggle notebook/session or a separate backup containing the actual GenTD26 source notebooks/scripts and the `GenTD26/final_consolidation` outputs. Generate a second read-only inventory over that location. The conversation logs alone are not a reproducible source bundle.

## Validation performed

- Extracted the user-provided source recovery ZIP into a temporary directory; the original uploaded archive was not modified.
- Ran `pytest -q` from the extracted backup project: **26 passed in 0.18 seconds** in this environment.
- Compared Git blob SHAs for all 17 package/test Python files against current GitHub `main`: exact matches.
- Confirmed the historical notebook and named handoff artifacts are already represented in the current GitHub tree.

This audit is a recovery/provenance record. It does not claim that the full Kaggle experiments were rerun or that GenTD26 has been migrated.
