"""Finite-N Fruit Tree designs from one frozen differentiated policy oracle."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions
import torch

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.mogym_pf_area import (
    PFAreaReference,
    environment_normalized_hypervolume,
    evaluate_pf_area_metrics,
    fruit_tree_soft_chart_area_factors,
    fruit_tree_soft_policies,
)
from surface.runtime.artifacts import (
    write_json_atomic,
    write_npz_atomic,
    write_text_atomic,
    write_yaml_atomic,
)
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.transport.bernstein_moser_nd import simplex_points
from surface.transport.finite_oracle_design import (
    balanced_sinkhorn_lloyd,
    sliced_rearrangement,
)

Array = np.ndarray
SOURCE_PATHS = (
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/run_fruit_tree_finite_oracle.py",
    "surface/evaluation/mogym_pf_area.py",
    "surface/transport/bernstein_moser_nd.py",
    "surface/transport/finite_oracle_design.py",
)


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _cloud(model, *, power: int, seed: int, beta: float) -> tuple[Array, Array, Array, Array]:
    intrinsic = simplex_points(2**power, model.objectives, seed=seed)
    barycentric = np.column_stack((1.0 - intrinsic.sum(axis=1), intrinsic))
    returns, _, area = fruit_tree_soft_chart_area_factors(
        model, barycentric, temperature=beta,
    )
    probability = area / area.sum()
    return barycentric, probability, returns, area


def _reference(model, *, power: int, scrambles: int, seed: int, beta: float) -> PFAreaReference:
    weights, returns, areas, ids = [], [], [], []
    for scramble in range(scrambles):
        block, _, block_returns, block_area = _cloud(
            model, power=power, seed=seed + 104729 * scramble, beta=beta,
        )
        weights.append(block)
        returns.append(block_returns)
        areas.append(block_area)
        ids.append(np.full(len(block), scramble, dtype=int))
    count = sum(len(block) for block in weights)
    return PFAreaReference(
        weights=np.vstack(weights),
        vector_returns=np.vstack(returns),
        area_factors=np.concatenate(areas),
        scramble_ids=np.concatenate(ids),
        bellman_residuals=np.zeros(count),
        policy_evaluation_residuals=np.zeros(count),
        samples_per_scramble=2**power,
        scrambles=scrambles,
        seed=seed,
    )


def _torch_chart(model, beta: float):
    def chart(points: torch.Tensor) -> torch.Tensor:
        values = points.detach().cpu().double().numpy()
        returns = fruit_tree_soft_chart_area_factors(
            model, values, temperature=beta,
        )[0]
        return torch.as_tensor(returns, dtype=points.dtype, device=points.device)
    return chart


def _report(rows: list[dict], resolved: Mapping[str, Any], effective_alpha: float) -> str:
    lines = [
        "# Fruit Tree finite-oracle point-design diagnostic", "",
        "This is a finite returned-policy design study, not a continuous exact-J transport certificate.", "",
        f"KL temperature beta = {resolved['beta']}; registered damping alpha = {resolved['alpha']} for {resolved['rounds']} rounds (effective static-target alpha = {effective_alpha:.8f}).", "",
        "| N | method | R1 | R2 / CV | area-IGD | p95 distance | environment HV | seconds |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: (item["returned_count"], item["method"])):
        lines.append(
            f"| {row['returned_count']} | {row['method']} | "
            f"{row['pf_area_mass_l1_residual']:.6g} | {row['pf_area_mass_cv']:.6g} | "
            f"{row['area_weighted_igd']:.6g} | {row['pf_area_distance_p95']:.6g} | "
            f"{row.get('hypervolume_normalized_environment_returns', float('nan')):.6g} | {row['wall_time_seconds']:.2f} |"
        )
    lines.extend(["", "The worst-cell Voronoi maximum is stored only as a raw diagnostic and is not used for selection.", ""])
    return "\n".join(lines)


def run(config: Mapping[str, Any], *, root: str | Path = ".", source_root: str | Path | None = None) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "fruit_tree_finite_oracle_design":
        raise ValueError("runner requires benchmark=fruit_tree_finite_oracle_design")
    model = make_tabular_momdp("fruit_tree", discount=float(resolved["gamma"]))
    beta = float(resolved["beta"])
    alpha = float(resolved["alpha"])
    rounds = int(resolved["rounds"])
    effective_alpha = 1.0 - (1.0 - alpha) ** rounds
    cloud, exact_probability, cloud_returns, cloud_area = _cloud(
        model, power=int(resolved["oracle_power"]), seed=int(resolved["seed"]), beta=beta,
    )
    uniform_probability = np.full(len(cloud), 1.0 / len(cloud))
    target_probability = (
        (1.0 - effective_alpha) * uniform_probability
        + effective_alpha * exact_probability
    )
    reference = _reference(
        model, power=int(resolved["evaluation_power"]),
        scrambles=int(resolved["evaluation_scrambles"]),
        seed=int(resolved["seed"]) + 100000, beta=beta,
    )
    output_root = Path(resolved.get("output_root", "results/mogym_v35/finite_oracle_design"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / "fruit_tree" / "m6" / f"{_stamp()}-{resolved['tag']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(run_dir / "config.resolved.yaml", resolved)
    write_json_atomic(run_dir / "manifest.json", RunManifest.create(
        resolved, root=source_root, source_paths=SOURCE_PATHS,
    ).as_dict())
    write_npz_atomic(
        run_dir / "finite_policy_oracle.npz",
        weights=cloud, probability=target_probability,
        exact_probability=exact_probability, vector_returns=cloud_returns,
        area_factors=cloud_area,
    )
    write_npz_atomic(
        run_dir / "independent_reference.npz",
        weights=reference.weights, vector_returns=reference.vector_returns,
        area_factors=reference.area_factors, scramble_ids=reference.scramble_ids,
    )
    rows = []
    torch_chart = _torch_chart(model, beta)
    for partition in resolved["partitions"]:
        initial = np.asarray(get_reference_directions(
            "das-dennis", model.objectives, n_partitions=int(partition),
        ), dtype=float)
        for method in resolved["methods"]:
            started = time.perf_counter()
            if method == "uniform":
                weights = initial.copy()
                diagnostics = {"role": "unchanged_lattice_control"}
            elif method == "sliced_rearrangement":
                design = sliced_rearrangement(
                    cloud, target_probability, initial,
                    iterations=int(resolved["sliced"]["iterations"]),
                    directions_per_iteration=int(resolved["sliced"]["directions_per_iteration"]),
                    step_size=float(resolved["sliced"]["step_size"]),
                    seed=int(resolved["seed"]) + 1009 * int(partition),
                )
                weights, diagnostics = design.barycentric, design.diagnostics
            elif method == "balanced_sinkhorn":
                settings = resolved["balanced_sinkhorn"]
                design = balanced_sinkhorn_lloyd(
                    cloud, target_probability, initial, chart_torch=torch_chart,
                    outer_iterations=int(settings["outer_iterations"]),
                    sinkhorn_iterations=int(settings["sinkhorn_iterations"]),
                    entropy_factors=tuple(float(x) for x in settings["entropy_factors"]),
                    damping=float(settings["damping"]),
                    device=str(settings.get("device", "cuda")),
                )
                weights, diagnostics = design.barycentric, design.diagnostics
            else:
                raise ValueError(f"unknown Fruit finite-oracle method: {method}")
            returns = fruit_tree_soft_chart_area_factors(
                model, weights, temperature=beta,
            )[0]
            policies = fruit_tree_soft_policies(model, weights, temperature=beta)
            compute_hv = len(weights) <= int(
                resolved.get("compute_hypervolume_max_returned_count", 10**9)
            )
            metrics, masses = evaluate_pf_area_metrics(
                returns, reference, model=model,
                compute_hypervolume=compute_hv,
            )
            elapsed = time.perf_counter() - started
            artifact = f"p{partition}-{method}.npz"
            write_npz_atomic(
                run_dir / artifact, weights=weights, policies=policies,
                vector_returns=returns, voronoi_masses=masses,
            )
            rows.append({
                "method": method,
                "partition": int(partition),
                "returned_count": len(weights),
                "artifact": artifact,
                "wall_time_seconds": elapsed,
                "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                "diagnostics": diagnostics,
                **metrics,
            })
            write_json_atomic(run_dir / "results.partial.json", rows)
    summary = {
        "status": "fruit_tree_finite_oracle_diagnostic_complete",
        "scientific_scope": "finite returned-policy design; not connected-cell or continuous-map certification",
        "beta": beta,
        "alpha": alpha,
        "rounds": rounds,
        "effective_static_target_alpha": effective_alpha,
        "oracle_points": len(cloud),
        "oracle_area_distortion": float(np.max(cloud_area) / np.min(cloud_area)),
        "rows": rows,
    }
    write_json_atomic(run_dir / "results.json", summary)
    write_text_atomic(run_dir / "REPORT.md", _report(rows, resolved, effective_alpha))
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run(load_and_resolve(args.config), root=args.root, source_root=args.source_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
