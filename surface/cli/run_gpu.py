"""CUDA entry point for controlled M=3 SURFACE experiments.

This module intentionally leaves the NumPy runner unchanged. It injects the
Torch transport implementation and writes manifests that hash the GPU-specific
source files.
"""

from __future__ import annotations

import argparse
import importlib
from functools import partial
from pathlib import Path
from typing import Any

from surface.io import load_config
from surface.runtime.artifacts import write_json_atomic, write_text_atomic, write_yaml_atomic
from surface.runtime.config import config_digest, resolve_config
from surface.runtime.manifest import RunManifest
from surface.transport.torch_moser import TorchBernsteinMoser


_GPU_SOURCE_PATHS = (
    "pyproject.toml",
    "surface/cli/__main__.py",
    "surface/cli/run.py",
    "surface/cli/run_gpu.py",
    "surface/controlled.py",
    "surface/io.py",
    "surface/runtime/config.py",
    "surface/runtime/manifest.py",
    "surface/algorithms/surface_m3.py",
    "surface/algorithms/oracle.py",
    "surface/benchmarks/controlled/m3.py",
    "surface/evaluation/pf_area.py",
    "surface/geometry/reconstruction.py",
    "surface/transport/bernstein_moser.py",
    "surface/transport/density.py",
    "surface/transport/rosenblatt.py",
    "surface/transport/torch_moser.py",
    "scripts/slurm_gpu.sbatch",
)


def _write_gpu_metadata(path: Path, config: dict[str, Any]) -> None:
    resolved = resolve_config(config)
    write_yaml_atomic(path / "config.yaml", resolved)
    write_yaml_atomic(path / "config.resolved.yaml", resolved)
    repository = Path(__file__).resolve().parents[2]
    manifest = RunManifest.create(
        resolved, root=repository, source_paths=_GPU_SOURCE_PATHS,
    )
    payload = manifest.as_dict()
    write_json_atomic(path / "manifest.json", payload)
    write_json_atomic(path / "environment.json", payload)
    write_json_atomic(path / "environment.lock.json", payload)
    write_text_atomic(path / "config.sha256", config_digest(resolved) + "\n")


def run_gpu(
    config: dict[str, Any], *, device: str = "cuda", batch_size: int = 65536,
) -> Path:
    """Run an M=3 config with Torch transport and explicit backend provenance."""
    if "mesh_level" not in config:
        raise ValueError("the Torch transport runner currently supports M=3 configurations only")
    resolved = resolve_config(config)
    execution = dict(resolved.get("execution", {}))
    execution.update({
        "backend": "torch",
        "device": device,
        "dtype": "float64",
        "batch_size": int(batch_size),
    })
    resolved["execution"] = execution
    if isinstance(resolved.get("transport"), dict):
        transport = dict(resolved["transport"])
        transport.update({"backend": "torch", "device": device})
        resolved["transport"] = transport

    runner = importlib.import_module("surface.cli.run")
    original_transport = runner.BernsteinMoser
    original_metadata = runner.write_metadata
    runner.BernsteinMoser = partial(
        TorchBernsteinMoser, device=device, batch_size=int(batch_size),
    )
    runner.write_metadata = _write_gpu_metadata
    try:
        return runner.run(resolved)
    finally:
        runner.BernsteinMoser = original_transport
        runner.write_metadata = original_metadata


def main() -> None:
    parser = argparse.ArgumentParser(prog="surface-gpu")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=65536)
    args = parser.parse_args()
    output = run_gpu(
        load_config(args.config), device=args.device, batch_size=args.batch_size,
    )
    print(output)


if __name__ == "__main__":
    main()

