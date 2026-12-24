"""Stable result bundles: numerical arrays in NPZ, configuration in JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def metadata_path(npz_path: Path) -> Path:
    return npz_path.with_suffix(".json")


def save_bundle(
    path: str | Path,
    arrays: dict[str, Any],
    metadata: dict[str, Any],
    *,
    force: bool = False,
) -> Path:
    target = Path(path)
    sidecar = metadata_path(target)
    if not force and (target.exists() or sidecar.exists()):
        raise FileExistsError(f"Result bundle already exists: {target}. Use --force to overwrite it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    sidecar.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return target


def load_bundle(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(
            f"Missing result bundle {target}. Run the matching 'generate' command first."
        )
    with np.load(target, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(metadata_path(target).read_text(encoding="utf-8"))
    return arrays, metadata
