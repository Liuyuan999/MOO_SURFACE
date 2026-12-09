"""Build the independent analytic-J PF-area reference for MO-Gym experiments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.mogym_pf_area import build_pf_area_reference
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest

SOURCE_PATHS = (
    "surface/benchmarks/mogym/adapter.py",
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/build_mogym_pf_reference.py",
    "surface/evaluation/mogym_pf_area.py",
    "surface/solvers/mdp.py",
    "surface/solvers/mdp_policy.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def run(
    config: Mapping[str, Any], *, root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "mogym_pf_area_reference":
        raise ValueError("reference builder requires benchmark=mogym_pf_area_reference")
    environment = str(resolved["environment"])
    gamma = float(resolved["gamma"])
    beta = float(resolved["beta"])
    tolerance = float(resolved.get("tolerance", 1e-11))
    model = make_tabular_momdp(environment, discount=gamma)
    expected = {
        "deep_sea_treasure": 2,
        "resource_gathering": 3,
        "fruit_tree": 6,
    }[environment]
    if model.objectives != expected:
        raise RuntimeError("official MO-Gymnasium objective dimension changed")

    output_root = Path(resolved.get("output_root", "results/mogym_v35/references"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / environment / f"m{model.objectives}" / f"{_timestamp()}-{resolved['tag']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(run_dir / "config.resolved.yaml", resolved)
    write_json_atomic(
        run_dir / "manifest.json",
        RunManifest.create(resolved, root=source_root, source_paths=SOURCE_PATHS).as_dict(),
    )

    started = time.perf_counter()
    reference = build_pf_area_reference(
        model,
        temperature=beta,
        samples_per_scramble=int(resolved["samples_per_scramble"]),
        scrambles=int(resolved.get("scrambles", 4)),
        seed=int(resolved.get("seed", 7)),
        tolerance=tolerance,
        workers=int(resolved.get("workers", 1)),
    )
    elapsed = time.perf_counter() - started
    write_npz_atomic(
        run_dir / "reference.npz",
        weights=reference.weights,
        vector_returns=reference.vector_returns,
        area_factors=reference.area_factors,
        scramble_ids=reference.scramble_ids,
        bellman_residuals=reference.bellman_residuals,
        policy_evaluation_residuals=reference.policy_evaluation_residuals,
    )
    diagnostics = {
        "status": "complete",
        "environment": environment,
        "objectives": model.objectives,
        "states": len(model.transitions),
        "actions": model.transitions.shape[1],
        "gamma": gamma,
        "beta": beta,
        "tolerance": tolerance,
        "samples_per_scramble": reference.samples_per_scramble,
        "scrambles": reference.scrambles,
        "total_samples": int(len(reference.weights)),
        "seed": reference.seed,
        "workers": int(resolved.get("workers", 1)),
        "minimum_area_factor": float(np.min(reference.area_factors)),
        "maximum_area_factor": float(np.max(reference.area_factors)),
        "maximum_bellman_residual": float(np.max(reference.bellman_residuals)),
        "maximum_policy_evaluation_residual": float(
            np.max(reference.policy_evaluation_residuals)
        ),
        "wall_time_seconds": elapsed,
        "formulation_source": model.formulation_source,
        "official_source_file": model.source_file,
        "official_source_sha256": model.source_sha256,
        "jacobian_protocol": (
            "implicit differentiation of soft Bellman fixed point and vector "
            "policy-evaluation equations"
        ),
    }
    checks = {
        "finite": bool(
            np.all(np.isfinite(reference.weights))
            and np.all(np.isfinite(reference.vector_returns))
            and np.all(np.isfinite(reference.area_factors))
        ),
        "positive_area": bool(np.min(reference.area_factors) > 0.0),
        "bellman_tolerance": bool(np.max(reference.bellman_residuals) <= tolerance),
        "policy_evaluation": bool(
            np.max(reference.policy_evaluation_residuals) <= 1e-10
        ),
        "sample_count": len(reference.weights)
        == reference.samples_per_scramble * reference.scrambles,
    }
    write_json_atomic(run_dir / "diagnostics.json", diagnostics)
    write_json_atomic(run_dir / "admission.json", {
        "admitted": all(checks.values()),
        "checks": checks,
    })
    if not all(checks.values()):
        raise RuntimeError(f"MO-Gym PF-area reference failed admission: {checks}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    arguments = parser.parse_args(argv)
    print(run(
        load_and_resolve(arguments.config), root=arguments.root,
        source_root=arguments.source_root,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
