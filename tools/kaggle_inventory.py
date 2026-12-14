#!/usr/bin/env python3
"""Inventory GPUFlux Kaggle working and backup files without modifying them.

Run inside Kaggle:
    python /kaggle/working/GPUFlux/tools/kaggle_inventory.py

The script writes JSON and CSV manifests under
    /kaggle/working/gpuflux_kaggle_inventory/

It records paths, sizes, extensions, timestamps, and SHA-256 hashes for files up
to 512 MiB. It never copies, moves, renames, deletes, or edits source artifacts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOTS = [
    Path("/kaggle/working/GPUFlux"),
    Path("/kaggle/working/GPUFlux_source"),
    Path("/kaggle/input/datasets/krishsri3010/gpuflux-dec-2026-backup"),
]
OUTPUT = Path("/kaggle/working/gpuflux_kaggle_inventory")
HASH_LIMIT = 512 * 1024 * 1024
SKIP_DIRS = {
    ".git", ".ipynb_checkpoints", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "node_modules", ".venv", "venv",
}

def sha256_file(path: Path) -> str | None:
    if path.stat().st_size > HASH_LIMIT:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def classify(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".py", ".ipynb", ".r", ".sh"}:
        return "source_or_notebook"
    if suffix in {".csv", ".parquet", ".feather", ".arrow", ".jsonl"}:
        return "tabular_data_or_trace"
    if suffix in {".json", ".yaml", ".yml", ".toml", ".ini"}:
        return "configuration_or_metadata"
    if suffix in {".md", ".txt", ".pdf", ".docx"}:
        return "documentation_or_report"
    if suffix in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}:
        return "figure_or_report"
    if suffix in {".pkl", ".pickle", ".joblib", ".pt", ".pth", ".onnx", ".npz", ".npy"}:
        return "model_or_binary_artifact"
    return "other"

def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    missing_roots = []
    for root in ROOTS:
        if not root.exists():
            missing_roots.append(str(root))
            continue
        for current, dirs, filenames in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (Path(current) / d).is_symlink())
            for filename in sorted(filenames):
                path = Path(current) / filename
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    stat = path.stat()
                    rel = str(path.relative_to(root))
                    digest = sha256_file(path)
                    rows.append({
                        "root": str(root),
                        "relative_path": rel,
                        "absolute_path": str(path),
                        "category": classify(path),
                        "extension": path.suffix.lower(),
                        "size_bytes": stat.st_size,
                        "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                        "sha256": digest or "",
                        "hash_skipped_over_512MiB": stat.st_size > HASH_LIMIT,
                    })
                except (OSError, PermissionError) as exc:
                    rows.append({
                        "root": str(root), "relative_path": str(path),
                        "absolute_path": str(path), "category": "inventory_error",
                        "extension": path.suffix.lower(), "size_bytes": "",
                        "modified_utc": "", "sha256": "", "hash_skipped_over_512MiB": str(exc),
                    })

    rows.sort(key=lambda r: (r["root"], r["relative_path"]))
    csv_path = OUTPUT / "file_manifest.csv"
    json_path = OUTPUT / "file_manifest.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [
            "root", "relative_path", "absolute_path", "category", "extension",
            "size_bytes", "modified_utc", "sha256", "hash_skipped_over_512MiB"
        ])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "roots_scanned": [str(root) for root in ROOTS if root.exists()],
        "missing_roots": missing_roots,
        "file_count": len(rows),
        "total_bytes": sum(r["size_bytes"] for r in rows if isinstance(r["size_bytes"], int)),
        "category_counts": {},
        "manifest_csv": str(csv_path),
        "manifest_json": str(json_path),
        "note": "Read-only inventory; no source files were changed.",
        "files": rows,
    }
    for row in rows:
        category = row["category"]
        summary["category_counts"][category] = summary["category_counts"].get(category, 0) + 1
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=2))
    print("\nInventory complete. Original Kaggle files were not modified.")

if __name__ == "__main__":
    main()
