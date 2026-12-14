# GenTD26 source provenance

The original user-provided notebook has 785 cells; the GenTD26 section is cells 721–772 (52 code cells). The recovery archive delivered with this work contains the unchanged notebook, verbatim extracted cells, ordered aggregate source, manifest, and SHA-256 hashes. The archive should be retained as the immutable provenance copy. The notebook has not been copied into Git history because it is a 7 MB generated notebook with outputs; its extracted source and archive are preserved separately.

The modular package in `src/gpuflux/gentd26/` refactors selected, testable components from notebook cells 730, 756 and 771. It is not a complete replacement for all notebook cells. The full acquisition, preprocessing, forecast comparison, V2.1–V2.6 experiment scripts remain available in the original notebook and recovery archive until each is independently modularized.

Two stored execution errors inside the GenTD26 section require review: cell 734 records `KeyError: 'total_qps'`; cell 749 records `TypeError: Object of type int64 is not JSON serializable`. Syntax validation alone does not establish a clean end-to-end rerun. V2.6.1 remains unavailable/not generated in the notebook's final consolidation.
