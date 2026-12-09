"""Compatibility wrappers for the shared runtime configuration and manifest API."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from surface.runtime.artifacts import write_json_atomic, write_text_atomic, write_yaml_atomic
from surface.runtime.config import config_digest, load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a manifest while preserving the legacy import path."""
    return load_and_resolve(path)


def _path_component(value: Any) -> str:
    """Return a portable artifact-hierarchy component."""
    component = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-.")
    return component or "unspecified"


def make_run_dir(config: dict[str, Any]) -> Path:
    """Create the architecture's tier/task/dimension/protocol/method run path."""
    resolved = resolve_config(config)
    root = Path(resolved.get("output_root", "results"))
    tier = _path_component(resolved.get("tier", "controlled"))
    benchmark = _path_component(resolved["benchmark"])
    dimension = _path_component(resolved.get(
        "dimension", "m3" if "mesh_level" in resolved else "m2"
    ))
    comparison = resolved.get("comparison")
    protocol = _path_component(
        comparison.get("protocol", "single") if isinstance(comparison, dict) else "single"
    )
    if "sweep_free_probes" in resolved:
        method = "resolution_sweep"
    elif any(isinstance(resolved.get(key), list) for key in ("mesh_level", "kappa", "inner_steps")):
        method = "parameter_sweep"
    elif ("method" not in resolved and isinstance(comparison, dict)
          and isinstance(comparison.get("methods"), list)):
        method = "matched_method_bundle"
    else:
        method = _path_component(resolved.get("method", "surface"))
    tag = _path_component(resolved.get("tag", benchmark))
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = root / tier / benchmark / dimension / protocol / method / f"{now}-{tag}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_metadata(path: Path, config: dict[str, Any]) -> None:
    """Write legacy metadata names plus the resolved manifest required by reports."""
    resolved = resolve_config(config)
    write_yaml_atomic(path / "config.yaml", resolved)
    write_yaml_atomic(path / "config.resolved.yaml", resolved)
    repository = Path(__file__).resolve().parents[1]
    manifest = RunManifest.create(
        resolved,
        root=repository,
        source_paths=(
            "surface/cli/__main__.py", "surface/cli/run.py", "surface/controlled.py",
            "surface/io.py", "surface/runtime/config.py", "surface/runtime/manifest.py",
            "surface/algorithms/surface_m3.py", "surface/algorithms/oracle.py",
            "surface/benchmarks/controlled/m3.py", "surface/evaluation/pf_area.py",
            "surface/transport/bernstein_moser.py", "surface/geometry/reconstruction.py",
            "surface/transport/rosenblatt.py", "scripts/slurm_controlled.sbatch",
        ),
    )
    payload = manifest.as_dict()
    write_json_atomic(path / "manifest.json", payload)
    write_json_atomic(path / "environment.json", payload)
    write_json_atomic(path / "environment.lock.json", payload)
    write_text_atomic(path / "config.sha256", config_digest(resolved) + "\n")
