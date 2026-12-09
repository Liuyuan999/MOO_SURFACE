"""Replay one fixed exact-J Fruit Tree map on much larger returned lattices."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import resource
import time
from typing import Any, Mapping

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions
from scipy.spatial import cKDTree
from scipy.stats import qmc

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.cli.run_fruit_tree_oracle_ladder import FruitTreeExactDensity
from surface.evaluation.mogym_pf_area import fruit_tree_soft_chart_area_factors
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.transport.bernstein_moser_nd import MoserMapND

Array = np.ndarray
SOURCE_PATHS = (
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/run_fruit_tree_oracle_ladder.py",
    "surface/cli/run_fruit_tree_resolution_replay.py",
    "surface/evaluation/mogym_pf_area.py",
    "surface/transport/bernstein_moser_nd.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _reference_block(objectives: int, power: int, *, seed: int) -> Array:
    uniforms = qmc.Sobol(objectives, scramble=True, seed=seed).random_base2(power)
    exponentials = -np.log(np.clip(uniforms, np.finfo(float).tiny, 1.0))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _stream_metrics(
    model,
    candidate_returns_by_method: Mapping[str, Array],
    *,
    temperature: float,
    reference_power: int,
    scrambles: int,
    seed: int,
    lower: Array,
    span: Array,
    batch_size: int,
) -> dict[str, dict]:
    trees = {
        method: cKDTree((returns - lower) / span)
        for method, returns in candidate_returns_by_method.items()
    }
    counts = {method: len(returns) for method, returns in candidate_returns_by_method.items()}
    recorded = {
        method: {"max_residuals": [], "l1s": [], "cvs": [], "fills": [], "igds": [], "empty": []}
        for method in trees
    }
    for scramble in range(scrambles):
        weights = _reference_block(
            model.objectives, reference_power,
            seed=seed + 104729 * scramble,
        )
        masses = {method: np.zeros(counts[method]) for method in trees}
        weighted_distances = {method: 0.0 for method in trees}
        fill_distances = {method: 0.0 for method in trees}
        total_area = 0.0
        for start in range(0, len(weights), batch_size):
            block = weights[start:start + batch_size]
            returns, _, area = fruit_tree_soft_chart_area_factors(
                model, block, temperature=temperature,
            )
            normalized = (returns - lower) / span
            total_area += float(np.sum(area))
            for method, tree in trees.items():
                distances, assignments = tree.query(normalized, k=1, workers=-1)
                masses[method] += np.bincount(
                    assignments, weights=area, minlength=counts[method],
                )
                weighted_distances[method] += float(np.dot(area, distances))
                fill_distances[method] = max(fill_distances[method], float(np.max(distances)))
        for method in trees:
            relative = counts[method] * masses[method] / total_area - 1.0
            recorded[method]["max_residuals"].append(float(np.max(np.abs(relative))))
            recorded[method]["l1s"].append(float(np.mean(np.abs(relative))))
            recorded[method]["cvs"].append(float(np.sqrt(np.mean(relative * relative))))
            recorded[method]["fills"].append(fill_distances[method])
            recorded[method]["igds"].append(weighted_distances[method] / total_area)
            recorded[method]["empty"].append(int(np.count_nonzero(masses[method] == 0.0)))
    ddof = 1 if scrambles > 1 else 0
    samples_per_scramble = 1 << reference_power
    outputs = {}
    for method, values in recorded.items():
        count = counts[method]
        outputs[method] = {
            "reference_samples_per_scramble": samples_per_scramble,
            "reference_scrambles": scrambles,
            "reference_samples_total": samples_per_scramble * scrambles,
            "expected_samples_per_returned_point_per_scramble": samples_per_scramble / count,
            "pf_area_voronoi_residual_by_scramble": values["max_residuals"],
            "pf_area_voronoi_residual": float(np.mean(values["max_residuals"])),
            "pf_area_voronoi_residual_standard_error": float(np.std(values["max_residuals"], ddof=ddof) / math.sqrt(scrambles)),
            "pf_area_voronoi_max_reporting_status": "raw_diagnostic_excluded_from_fruit_tree_paper_reporting",
            "pf_area_mass_l1_residual_by_scramble": values["l1s"],
            "pf_area_mass_l1_residual": float(np.mean(values["l1s"])),
            "pf_area_mass_l1_residual_standard_error": float(np.std(values["l1s"], ddof=ddof) / math.sqrt(scrambles)),
            "pf_area_voronoi_cv_by_scramble": values["cvs"],
            "pf_area_voronoi_cv": float(np.mean(values["cvs"])),
            "pf_area_voronoi_cv_standard_error": float(np.std(values["cvs"], ddof=ddof) / math.sqrt(scrambles)),
            "pf_area_mass_rms_residual": float(np.mean(values["cvs"])),
            "pf_area_fill_distance_by_scramble": values["fills"],
            "pf_area_fill_distance": float(np.mean(values["fills"])),
            "pf_area_fill_distance_standard_error": float(np.std(values["fills"], ddof=ddof) / math.sqrt(scrambles)),
            "area_weighted_igd_by_scramble": values["igds"],
            "area_weighted_igd": float(np.mean(values["igds"])),
            "area_weighted_igd_standard_error": float(np.std(values["igds"], ddof=ddof) / math.sqrt(scrambles)),
            "zero_sample_cells_by_scramble": values["empty"],
            "worst_cell_residual_resolution": (
                "adequate_scouting" if samples_per_scramble / count >= 64.0
                else "underresolved_for_worst_cell_claim"
            ),
        }
    return outputs

def run(
    config: Mapping[str, Any], *, partition: int, root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "fruit_tree_exact_map_resolution_replay":
        raise ValueError("wrong benchmark for Fruit Tree map replay")
    levels = {int(key): int(value) for key, value in resolved["reference_power_by_partition"].items()}
    if partition not in levels:
        raise ValueError(f"unregistered replay partition {partition}")
    model = make_tabular_momdp("fruit_tree", discount=float(resolved["gamma"]))
    map_path = Path(resolved["map_artifact"])
    if not map_path.is_absolute():
        map_path = root / map_path
    if not map_path.is_file():
        raise FileNotFoundError(f"transport map artifact missing: {map_path}")
    with np.load(map_path) as data:
        coefficients = np.asarray(data["coefficients"])
        degree = int(data["degree"])
        flow_steps = int(data["flow_steps"])
        normalizer = float(data["density_normalizer"])
    density = FruitTreeExactDensity(
        model, temperature=float(resolved["beta"]),
        samples=int(resolved.get("normalization_check_samples", 4096)),
        seed=int(resolved["seed"]) + partition,
        batch_size=int(resolved.get("density_batch_size", 2048)),
    )
    density.normalizer = normalizer
    map_ = MoserMapND(
        degree=degree,
        coefficients=coefficients,
        density=density,
        flow_steps=flow_steps,
        objectives=6,
        device=str(resolved.get("device", "cuda")),
        batch_size=int(resolved.get("map_batch_size", 8192)),
    )
    barycentric = np.asarray(
        get_reference_directions("das-dennis", 6, n_partitions=partition),
        dtype=float,
    )
    expected = math.comb(partition + 5, 5)
    if len(barycentric) != expected:
        raise RuntimeError("Das-Dennis cardinality changed")
    started = time.perf_counter()
    transported_intrinsic = map_.apply(barycentric[:, 1:])
    transported = np.column_stack((
        1.0 - transported_intrinsic.sum(axis=1), transported_intrinsic,
    ))
    minimum_barycentric = float(np.min(transported))
    if minimum_barycentric < -1.0e-8:
        raise RuntimeError("replayed map left the simplex")
    correction = float(np.max(np.maximum(-transported, 0.0)))
    transported = np.maximum(transported, 0.0)
    transported /= transported.sum(axis=1, keepdims=True)
    map_seconds = time.perf_counter() - started

    frozen_reference = Path(resolved["frozen_reference_artifact"])
    if not frozen_reference.is_absolute():
        frozen_reference = root / frozen_reference
    with np.load(frozen_reference) as data:
        frozen_returns = np.asarray(data["vector_returns"])
    lower = frozen_returns.min(axis=0)
    span = np.maximum(frozen_returns.max(axis=0) - lower, 1.0e-12)

    output_root = Path(resolved.get("output_root", "results/mogym_v35/oracle_transport_resolution"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / "fruit_tree" / "m6" / f"p{partition}" / f"{_timestamp()}-{resolved['tag']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(run_dir / "config.resolved.yaml", {**resolved, "active_partition": partition})
    write_json_atomic(run_dir / "manifest.json", RunManifest.create(
        {**resolved, "active_partition": partition}, root=source_root,
        source_paths=SOURCE_PATHS,
    ).as_dict())

    weights_by_method = {
        "uniform": barycentric,
        "oracle_j_map_replay": transported,
    }
    candidate_returns_by_method = {
        method: fruit_tree_soft_chart_area_factors(
            model, weights, temperature=float(resolved["beta"]),
        )[0]
        for method, weights in weights_by_method.items()
    }
    metric_started = time.perf_counter()
    metrics_by_method = _stream_metrics(
        model,
        candidate_returns_by_method,
        temperature=float(resolved["beta"]),
        reference_power=levels[partition],
        scrambles=int(resolved["scrambles"]),
        seed=int(resolved["seed"]) + 10000 * partition,
        lower=lower,
        span=span,
        batch_size=int(resolved.get("evaluation_batch_size", 4096)),
    )
    metric_seconds = time.perf_counter() - metric_started
    rows = []
    for method, weights in weights_by_method.items():
        artifact = f"{method}.npz"
        write_npz_atomic(
            run_dir / artifact,
            weights=weights,
            vector_returns=candidate_returns_by_method[method],
        )
        rows.append({
            "method": method,
            "partitions": partition,
            "returned_count": len(weights),
            "artifact": artifact,
            "map_apply_wall_time_seconds": map_seconds if method != "uniform" else 0.0,
            "shared_evaluation_wall_time_seconds": metric_seconds,
            "minimum_transported_barycentric": minimum_barycentric,
            "maximum_numerical_simplex_correction": correction,
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "hypervolume_status": "not_computed_exact_6d_hv_is_not_scalable_and_not_the_resolution_question",
            **metrics_by_method[method],
        })
        write_json_atomic(run_dir / "results.partial.json", rows)
    write_json_atomic(run_dir / "results.json", rows)
    write_json_atomic(run_dir / "decision.json", {
        "status": "fixed_nonadmitted_map_resolution_diagnostic_complete",
        "map_artifact": str(map_path),
        "map_was_refit": False,
        "interpretation": (
            "This isolates returned-cardinality effects conditional on the fixed exact-J map. "
            "It cannot certify a map that failed the independent transport diagnostic."
        ),
    })
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--partition", required=True, type=int)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run(
        load_and_resolve(args.config), partition=args.partition,
        root=args.root, source_root=args.source_root,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
