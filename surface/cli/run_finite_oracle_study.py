"""Screen finite-N oracle point designs on analytic high-dimensional charts.

The optimizer receives only a frozen finite weighted cloud.  Analytic area
factors are used again only on independently scrambled evaluation clouds, so
this study does not grant any method a continuous exact-J transport oracle.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from math import comb
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
from pymoo.util.ref_dirs import get_reference_directions
from scipy.spatial import cKDTree
import torch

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
    FiniteDesignResult,
    balanced_sinkhorn_lloyd,
    kernel_herding,
    laguerre_capacity_lloyd_torch,
    sliced_rearrangement,
    soft_voronoi_mass_descent,
    support_points,
    weighted_lloyd,
)

Array = np.ndarray
SOURCE_PATHS = (
    "surface/cli/run_finite_oracle_study.py",
    "surface/transport/finite_oracle_design.py",
    "surface/transport/bernstein_moser_nd.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _chart_numpy(barycentric: Array, *, kind: str, kappa: float) -> Array:
    weights = np.asarray(barycentric, dtype=float)
    if kind == "dtlz2":
        return weights / np.linalg.norm(weights, axis=1, keepdims=True)
    if kind == "radial":
        center = np.full(weights.shape[1], 1.0 / weights.shape[1])
        scale = np.exp(kappa * np.sum((weights - center) ** 2, axis=1))
        return scale[:, None] * weights
    raise ValueError(f"unknown analytic chart: {kind}")


def _chart_torch(barycentric: torch.Tensor, *, kind: str, kappa: float) -> torch.Tensor:
    if kind == "dtlz2":
        return barycentric / torch.linalg.vector_norm(barycentric, dim=1, keepdim=True)
    if kind == "radial":
        center = torch.full_like(barycentric, 1.0 / barycentric.shape[1])
        scale = torch.exp(kappa * torch.sum((barycentric - center) ** 2, dim=1))
        return scale[:, None] * barycentric
    raise ValueError(f"unknown analytic chart: {kind}")


def _area_factor(barycentric: Array, *, kind: str, kappa: float) -> Array:
    weights = np.asarray(barycentric, dtype=float)
    objectives = weights.shape[1]
    coordinate = np.vstack((-np.ones((1, objectives - 1)), np.eye(objectives - 1)))
    if kind == "dtlz2":
        norm = np.linalg.norm(weights, axis=1)
        image = weights / norm[:, None]
        derivative = (
            np.eye(objectives)[None] - image[:, :, None] * image[:, None, :]
        ) / norm[:, None, None]
    elif kind == "radial":
        center = np.full(objectives, 1.0 / objectives)
        displacement = weights - center
        radial = np.exp(kappa * np.sum(displacement**2, axis=1))
        derivative = radial[:, None, None] * (
            np.eye(objectives)[None]
            + weights[:, :, None] * (2.0 * kappa * displacement)[:, None, :]
        )
    else:
        raise ValueError(f"unknown analytic chart: {kind}")
    jacobian = np.einsum("nom,mi->noi", derivative, coordinate)
    gram = np.einsum("noi,noj->nij", jacobian, jacobian)
    return np.sqrt(np.maximum(np.linalg.det(gram), 0.0))


def _finite_oracle(power: int, objectives: int, *, seed: int, kind: str, kappa: float) -> tuple[Array, Array, dict]:
    intrinsic = simplex_points(2**power, objectives, seed=seed)
    barycentric = np.column_stack((1.0 - intrinsic.sum(axis=1), intrinsic))
    area = _area_factor(barycentric, kind=kind, kappa=kappa)
    weights = area / area.sum()
    return barycentric, weights, {
        "points": len(barycentric),
        "effective_sample_size": float(1.0 / np.sum(weights**2)),
        "measured_area_distortion": float(np.max(area) / np.min(area)),
        "weight_max_to_uniform": float(len(weights) * np.max(weights)),
    }


def _metrics(sites: Array, *, power: int, scrambles: int, seed: int, kind: str, kappa: float) -> dict:
    sites_pf = _chart_numpy(sites, kind=kind, kappa=kappa)
    tree = cKDTree(sites_pf)
    records = []
    for scramble in range(scrambles):
        cloud, weights, _ = _finite_oracle(
            power, sites.shape[1], seed=seed + 104729 * scramble,
            kind=kind, kappa=kappa,
        )
        cloud_pf = _chart_numpy(cloud, kind=kind, kappa=kappa)
        distance, assignment = tree.query(cloud_pf, k=1, workers=-1)
        cell_mass = np.bincount(assignment, weights=weights, minlength=len(sites))
        relative = len(sites) * cell_mass - 1.0
        positive = cell_mass > 0.0
        records.append({
            "r1": float(np.mean(np.abs(relative))),
            "r2_cv": float(np.sqrt(np.mean(relative**2))),
            "r_infinity_raw": float(np.max(np.abs(relative))),
            "area_igd": float(np.dot(weights, distance)),
            "distance_p95": float(np.quantile(distance, 0.95)),
            "fill_raw": float(np.max(distance)),
            "entropy_evenness": float(-np.sum(cell_mass[positive] * np.log(cell_mass[positive])) / np.log(len(sites))),
            "empty_cells": int(np.count_nonzero(cell_mass == 0.0)),
        })
    output: dict[str, Any] = {"by_scramble": records}
    for key in ("r1", "r2_cv", "r_infinity_raw", "area_igd", "distance_p95", "fill_raw", "entropy_evenness", "empty_cells"):
        values = np.asarray([row[key] for row in records], dtype=float)
        output[key] = float(np.mean(values))
        output[f"{key}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    output["evaluation_points_per_scramble"] = 2**power
    output["scrambles"] = scrambles
    output["r_infinity_reporting_status"] = "raw_sampling_sensitive_diagnostic_only"
    return output


def _method(
    name: str, cloud: Array, weights: Array, initial: Array,
    *, kind: str, kappa: float, settings: Mapping[str, Any], seed: int,
) -> FiniteDesignResult:
    chart = lambda x: _chart_numpy(x, kind=kind, kappa=kappa)
    chart_t = lambda x: _chart_torch(x, kind=kind, kappa=kappa)
    if name == "uniform":
        return FiniteDesignResult(initial.copy(), {"role": "unchanged_lattice_control"})
    if name == "weighted_lloyd":
        return weighted_lloyd(
            cloud, weights, initial, chart=chart,
            iterations=int(settings.get("iterations", 40)),
            damping=float(settings.get("damping", 0.8)),
        )
    if name == "kernel_herding":
        return kernel_herding(
            cloud, weights, initial, chart=chart,
            candidate_count=int(settings.get("candidate_count", min(len(cloud), 4096))),
            bandwidth=settings.get("bandwidth"), seed=seed,
        )
    if name == "sliced_rearrangement":
        return sliced_rearrangement(
            cloud, weights, initial,
            iterations=int(settings.get("iterations", 40)),
            directions_per_iteration=int(settings.get("directions_per_iteration", 32)),
            step_size=float(settings.get("step_size", 0.5)), seed=seed,
        )
    if name == "balanced_sinkhorn":
        return balanced_sinkhorn_lloyd(
            cloud, weights, initial, chart_torch=chart_t,
            outer_iterations=int(settings.get("outer_iterations", 24)),
            sinkhorn_iterations=int(settings.get("sinkhorn_iterations", 160)),
            entropy_factors=tuple(float(x) for x in settings.get("entropy_factors", (0.2, 0.1, 0.05, 0.02))),
            damping=float(settings.get("damping", 0.8)),
            device=str(settings.get("device", "cuda")),
        )
    if name == "laguerre_capacity":
        return laguerre_capacity_lloyd_torch(
            cloud, weights, initial, chart_torch=chart_t,
            outer_iterations=int(settings.get("outer_iterations", 30)),
            dual_steps=int(settings.get("dual_steps", 6)),
            dual_step_size=float(settings.get("dual_step_size", 0.5)),
            site_damping=float(settings.get("site_damping", 0.5)),
            batch_size=int(settings.get("batch_size", 4096)),
            device=str(settings.get("device", "cuda")),
        )
    if name == "support_points":
        return support_points(
            cloud, weights, initial, chart_torch=chart_t,
            iterations=int(settings.get("iterations", 200)),
            learning_rate=float(settings.get("learning_rate", 0.03)),
            device=str(settings.get("device", "cuda")),
        )
    if name == "soft_voronoi":
        return soft_voronoi_mass_descent(
            cloud, weights, initial, chart_torch=chart_t,
            iterations=int(settings.get("iterations", 240)),
            learning_rate=float(settings.get("learning_rate", 0.02)),
            temperature_factors=tuple(float(x) for x in settings.get("temperature_factors", (0.2, 0.1, 0.05, 0.02))),
            quantization_weight=float(settings.get("quantization_weight", 0.02)),
            device=str(settings.get("device", "cuda")),
        )
    raise ValueError(f"unknown finite-oracle method: {name}")


def _report(rows: list[dict], oracle: dict, config: Mapping[str, Any]) -> str:
    lines = [
        "# Finite-N oracle design screen", "",
        "This diagnostic compacts a frozen finite weighted oracle cloud. No method receives a continuous exact-J transport oracle.", "",
        f"- chart: `{config['chart']['kind']}`; M={config['objectives']}; N={rows[0]['returned_count']}",
        f"- training oracle: {oracle['points']} points; measured area distortion {oracle['measured_area_distortion']:.6g}",
        f"- independent evaluation: {rows[0]['metrics']['evaluation_points_per_scramble']} points x {rows[0]['metrics']['scrambles']} scrambles", "",
        "| method | R1 | R2 / CV | area-IGD | p95 distance | raw Rinf | seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda x: x["metrics"]["r2_cv"]):
        metric = row["metrics"]
        lines.append(
            f"| {row['method']} | {metric['r1']:.6g} | {metric['r2_cv']:.6g} | "
            f"{metric['area_igd']:.6g} | {metric['distance_p95']:.6g} | "
            f"{metric['r_infinity_raw']:.6g} | {row['wall_time_seconds']:.2f} |"
        )
    lines.extend(["", "`raw Rinf` is retained only as a sampling-sensitive diagnostic; it is not the selection criterion.", ""])
    return "\n".join(lines)


def _plot(rows: list[dict], path: Path) -> None:
    ordered = sorted(rows, key=lambda row: row["metrics"]["r2_cv"])
    labels = [row["method"].replace("_", " ") for row in ordered]
    r2 = [row["metrics"]["r2_cv"] for row in ordered]
    r2_sd = [row["metrics"]["r2_cv_sd"] for row in ordered]
    igd = [row["metrics"]["area_igd"] for row in ordered]
    igd_sd = [row["metrics"]["area_igd_sd"] for row in ordered]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = ["#0072B2" if row["method"] != "uniform" else "#E69F00" for row in ordered]
    axes[0].barh(labels, r2, xerr=r2_sd, color=colors, alpha=0.9)
    axes[0].set_xlabel(r"finite PF-area residual $R_2$ / CV")
    axes[0].set_title("mass balance (lower is better)")
    axes[1].barh(labels, igd, xerr=igd_sd, color=colors, alpha=0.9)
    axes[1].set_xlabel("area-weighted IGD")
    axes[1].set_title("quantization (lower is better)")
    for axis in axes:
        axis.grid(axis="x", alpha=0.25)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def run(config: Mapping[str, Any], *, root: str | Path = ".", source_root: str | Path | None = None) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "finite_oracle_transport_screen":
        raise ValueError("runner requires benchmark=finite_oracle_transport_screen")
    objectives = int(resolved["objectives"])
    if objectives < 4:
        raise ValueError("finite-oracle higher-dimensional screen requires M>=4")
    partition = int(resolved["partition"])
    initial = np.asarray(get_reference_directions("das-dennis", objectives, n_partitions=partition), dtype=float)
    expected = comb(partition + objectives - 1, objectives - 1)
    if len(initial) != expected:
        raise RuntimeError("Das-Dennis returned an unexpected cardinality")
    kind = str(resolved["chart"]["kind"])
    kappa = float(resolved["chart"].get("kappa", 0.0))
    cloud, weights, oracle = _finite_oracle(
        int(resolved["oracle_power"]), objectives, seed=int(resolved["seed"]),
        kind=kind, kappa=kappa,
    )
    output_root = Path(resolved.get("output_root", "results/finite_oracle_transport"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / f"m{objectives}" / f"{_timestamp()}-{resolved['tag']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(run_dir / "config.resolved.yaml", resolved)
    write_json_atomic(run_dir / "manifest.json", RunManifest.create(
        resolved, root=source_root, source_paths=SOURCE_PATHS,
    ).as_dict())
    write_npz_atomic(run_dir / "finite_oracle.npz", barycentric=cloud, weights=weights)
    rows = []
    for index, spec in enumerate(resolved["methods"]):
        name = str(spec["name"])
        method_id = str(spec.get("id", name))
        method_power = int(spec.get("oracle_power", resolved["oracle_power"]))
        method_cloud, method_weights, method_oracle = (
            (cloud, weights, oracle)
            if method_power == int(resolved["oracle_power"])
            else _finite_oracle(
                method_power, objectives, seed=int(resolved["seed"]),
                kind=kind, kappa=kappa,
            )
        )
        started = time.perf_counter()
        design = _method(
            name, method_cloud, method_weights, initial, kind=kind, kappa=kappa,
            settings=spec, seed=int(resolved["seed"]) + 1009 * index,
        )
        elapsed = time.perf_counter() - started
        metrics = _metrics(
            design.barycentric,
            power=int(resolved["evaluation_power"]),
            scrambles=int(resolved["evaluation_scrambles"]),
            seed=int(resolved["seed"]) + 100000 + 1009 * index,
            kind=kind, kappa=kappa,
        )
        row = {
            "method": method_id,
            "algorithm": name,
            "training_oracle": method_oracle,
            "returned_count": len(design.barycentric),
            "pinned_corners": objectives,
            "wall_time_seconds": elapsed,
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "diagnostics": design.diagnostics,
            "metrics": metrics,
        }
        rows.append(row)
        write_npz_atomic(
            run_dir / f"{method_id}.npz",
            barycentric=design.barycentric,
            objectives=_chart_numpy(design.barycentric, kind=kind, kappa=kappa),
        )
        write_json_atomic(run_dir / "results.partial.json", {"oracle": oracle, "rows": rows})
    uniform = next(row for row in rows if row["method"] == "uniform")
    for row in rows:
        row["relative_to_uniform"] = {
            key: float(row["metrics"][key] / uniform["metrics"][key])
            for key in ("r1", "r2_cv", "area_igd", "distance_p95")
            if uniform["metrics"][key] > 0.0
        }
    eligible = [row for row in rows if row["method"] != "uniform"]
    selected = min(eligible, key=lambda row: (row["metrics"]["r2_cv"], row["metrics"]["area_igd"]))
    summary = {
        "status": "finite_oracle_screen_complete",
        "scientific_scope": "finite-N point design diagnostic; not a continuous transport certificate",
        "oracle": oracle,
        "selection_rule": "minimum independent mean R2/CV, tie-broken by area-IGD",
        "selected_method": selected["method"],
        "rows": rows,
    }
    write_json_atomic(run_dir / "results.json", summary)
    write_text_atomic(run_dir / "REPORT.md", _report(rows, oracle, resolved))
    _plot(rows, run_dir / "finite_oracle_screen.png")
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
