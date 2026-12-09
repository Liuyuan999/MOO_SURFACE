"""Streaming high-N Fruit Tree diagnostic for GPU sliced finite transport."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions
import torch

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.cli.run_fruit_tree_resolution_replay import _stream_metrics
from surface.evaluation.mogym_pf_area import (
    fruit_tree_soft_chart_area_factors,
    fruit_tree_soft_policies,
)
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.transport.bernstein_moser_nd import simplex_points
from surface.transport.finite_oracle_design import (
    laguerre_capacity_lloyd_torch,
    sliced_rearrangement_torch,
)

Array = np.ndarray
SOURCE_PATHS = (
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/run_fruit_tree_finite_oracle_high_n.py",
    "surface/cli/run_fruit_tree_resolution_replay.py",
    "surface/evaluation/mogym_pf_area.py",
    "surface/transport/bernstein_moser_nd.py",
    "surface/transport/finite_oracle_design.py",
)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _finite_oracle(model, *, power: int, seed: int, beta: float, batch_size: int) -> tuple[Array, Array, Array, dict]:
    intrinsic = simplex_points(2**power, model.objectives, seed=seed)
    weights = np.column_stack((1.0 - intrinsic.sum(axis=1), intrinsic))
    areas, returns = [], []
    for start in range(0, len(weights), batch_size):
        values, _, area = fruit_tree_soft_chart_area_factors(
            model, weights[start:start + batch_size], temperature=beta,
        )
        returns.append(values)
        areas.append(area)
    area = np.concatenate(areas)
    probability = area / area.sum()
    return weights, probability, np.concatenate(returns), {
        "points": len(weights),
        "measured_area_distortion": float(np.max(area) / np.min(area)),
        "effective_sample_size": float(1.0 / np.sum(probability**2)),
    }


def run(config: Mapping[str, Any], *, partition: int, root: str | Path = ".", source_root: str | Path | None = None) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "fruit_tree_finite_oracle_high_n":
        raise ValueError("wrong benchmark for high-N finite-oracle runner")
    registered = [int(value) for value in resolved["partitions"]]
    if partition not in registered:
        raise ValueError("partition is not registered")
    model = make_tabular_momdp("fruit_tree", discount=float(resolved["gamma"]))
    beta = float(resolved["beta"])
    alpha = float(resolved["alpha"])
    effective_alpha = 1.0 - (1.0 - alpha) ** int(resolved["rounds"])
    cloud, exact_probability, cloud_returns, oracle = _finite_oracle(
        model, power=int(resolved["oracle_power"]), seed=int(resolved["seed"]),
        beta=beta, batch_size=int(resolved["batch_size"]),
    )
    probability = (
        effective_alpha * exact_probability
        + (1.0 - effective_alpha) / len(exact_probability)
    )
    initial = np.asarray(get_reference_directions(
        "das-dennis", model.objectives, n_partitions=partition,
    ), dtype=float)
    expected = math.comb(partition + model.objectives - 1, model.objectives - 1)
    if len(initial) != expected:
        raise RuntimeError("Das-Dennis cardinality changed")
    started = time.perf_counter()
    finite_method = str(resolved.get("finite_method", "sliced"))
    if finite_method == "sliced":
        settings = resolved["sliced"]
        design = sliced_rearrangement_torch(
            cloud, probability, initial,
            iterations=int(settings["iterations"]),
            directions_per_iteration=int(settings["directions_per_iteration"]),
            step_size=float(settings["step_size"]),
            seed=int(resolved["seed"]) + partition,
            device=str(settings.get("device", "cuda")),
        )
        method_name = "sliced_finite_oracle"
    elif finite_method == "laguerre_capacity":
        settings = resolved["laguerre_capacity"]
        def chart_torch(points: torch.Tensor) -> torch.Tensor:
            values = fruit_tree_soft_chart_area_factors(
                model, points.detach().cpu().double().numpy(), temperature=beta,
            )[0]
            return torch.as_tensor(values, dtype=points.dtype, device=points.device)
        design = laguerre_capacity_lloyd_torch(
            cloud, probability, initial, chart_torch=chart_torch,
            cloud_features=cloud_returns,
            outer_iterations=int(settings["outer_iterations"]),
            dual_steps=int(settings["dual_steps"]),
            dual_step_size=float(settings["dual_step_size"]),
            site_damping=float(settings["site_damping"]),
            batch_size=int(settings.get("batch_size", 4096)),
            device=str(settings.get("device", "cuda")),
        )
        method_name = "laguerre_capacity_finite_oracle"
    else:
        raise ValueError(f"unknown finite_method: {finite_method}")
    design_seconds = time.perf_counter() - started
    weights_by_method = {
        "uniform": initial,
        method_name: design.barycentric,
    }
    returns_by_method = {
        method: fruit_tree_soft_chart_area_factors(
            model, weights, temperature=beta,
        )[0]
        for method, weights in weights_by_method.items()
    }
    frozen_reference = Path(resolved["frozen_reference_artifact"])
    if not frozen_reference.is_absolute():
        frozen_reference = root / frozen_reference
    with np.load(frozen_reference) as data:
        frozen_returns = np.asarray(data["vector_returns"])
    lower = frozen_returns.min(axis=0)
    span = np.maximum(frozen_returns.max(axis=0) - lower, 1.0e-12)
    metric_started = time.perf_counter()
    metrics = _stream_metrics(
        model, returns_by_method, temperature=beta,
        reference_power=int(resolved["evaluation_power"]),
        scrambles=int(resolved["evaluation_scrambles"]),
        seed=int(resolved["seed"]) + 10000 * partition,
        lower=lower, span=span, batch_size=int(resolved["batch_size"]),
    )
    metric_seconds = time.perf_counter() - metric_started
    output_root = Path(resolved.get("output_root", "results/mogym_v35/finite_oracle_high_n"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / "fruit_tree" / "m6" / f"p{partition}" / f"{_stamp()}-{resolved['tag']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    active = {**resolved, "active_partition": partition}
    write_yaml_atomic(run_dir / "config.resolved.yaml", active)
    write_json_atomic(run_dir / "manifest.json", RunManifest.create(
        active, root=source_root, source_paths=SOURCE_PATHS,
    ).as_dict())
    write_npz_atomic(run_dir / "finite_oracle.npz", weights=cloud, probability=probability)
    rows = []
    for method, weights in weights_by_method.items():
        policies = fruit_tree_soft_policies(model, weights, temperature=beta)
        artifact = f"{method}.npz"
        write_npz_atomic(
            run_dir / artifact, weights=weights, policies=policies,
            vector_returns=returns_by_method[method],
        )
        rows.append({
            "method": method,
            "partition": partition,
            "returned_count": len(weights),
            "artifact": artifact,
            "design_wall_time_seconds": design_seconds if method != "uniform" else 0.0,
            "shared_evaluation_wall_time_seconds": metric_seconds,
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "hypervolume_status": "not_computed_exact_6d_hv_is_not_scalable_and_not_the_resolution_question",
            **metrics[method],
        })
    write_json_atomic(run_dir / "results.json", rows)
    write_json_atomic(run_dir / "decision.json", {
        "status": "high_n_finite_oracle_resolution_diagnostic_complete",
        "oracle": oracle,
        "effective_static_target_alpha": effective_alpha,
        "finite_method": finite_method,
        "finite_design": design.diagnostics,
        "scientific_scope": "finite returned-policy resolution; no continuous-map certificate",
    })
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--partition", required=True, type=int)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run(load_and_resolve(args.config), partition=args.partition, root=args.root, source_root=args.source_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
