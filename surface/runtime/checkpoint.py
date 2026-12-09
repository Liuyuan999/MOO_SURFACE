"""Atomic versioned checkpoints for restartable experiment rounds."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from surface.runtime.artifacts import write_json_atomic, write_npz_atomic


def _canonical(value: Any) -> str:
    if is_dataclass(value):
        value = asdict(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def save_round_checkpoint(
    directory: str | Path, *, round_completed: int, settings: Any,
    arrays: Mapping[str, Any], metadata: Mapping[str, Any],
) -> Path:
    """Commit NPZ, metadata, then a latest pointer; partial writes are ignored."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    stem = f"round-{round_completed:04d}"
    write_npz_atomic(root / f"{stem}.npz", **arrays)
    write_json_atomic(root / f"{stem}.json", {
        "schema_version": "surface-round-checkpoint-v1",
        "round_completed": int(round_completed),
        "settings_signature": _canonical(settings),
        **dict(metadata),
    })
    write_json_atomic(root / "latest.json", {
        "schema_version": "surface-round-checkpoint-pointer-v1",
        "round_completed": int(round_completed),
        "stem": stem,
    })
    return root / f"{stem}.json"


def load_round_checkpoint(
    directory: str | Path, *, settings: Any,
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    root = Path(directory)
    pointer_path = root / "latest.json"
    if not pointer_path.is_file():
        return None
    with pointer_path.open(encoding="utf-8") as handle:
        pointer = json.load(handle)
    stem = str(pointer["stem"])
    metadata_path, arrays_path = root / f"{stem}.json", root / f"{stem}.npz"
    if not metadata_path.is_file() or not arrays_path.is_file():
        raise RuntimeError(f"incomplete checkpoint commit referenced by {pointer_path}")
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("settings_signature") != _canonical(settings):
        raise RuntimeError("checkpoint settings do not match the requested experiment")
    with np.load(arrays_path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    return arrays, metadata
