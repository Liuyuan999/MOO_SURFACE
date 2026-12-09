"""Read-only inspection of a completed run's independent evaluation payload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_evaluation(run_directory: str | Path) -> dict[str, Any]:
    """Load metrics and manifest without recomputing or relabeling a result."""
    directory = Path(run_directory)
    metrics_path, manifest_path = directory / "metrics.json", directory / "manifest.json"
    if not metrics_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("run directory needs metrics.json and manifest.json")
    return {"manifest": json.loads(manifest_path.read_text()), "metrics": json.loads(metrics_path.read_text())}
