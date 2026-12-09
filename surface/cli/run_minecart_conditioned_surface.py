"""Compare Uniform and SURFACE queries to one frozen Minecart GPI model."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Mapping

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from surface.algorithms.general_synthetic import run_surface_shared, run_uniform_shared
from surface.cli.run_continuous_rl_ppo import _solver_slots, _surface, _transport
from surface.cli.run_minecart_gpi_preflight import _agent, _make_env
from surface.evaluation.common import smooth_uniformity, spacing, uniformity
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.solvers.minecart_gpi import FrozenMinecartGPISolver


SOURCE_PATHS = (
    "surface/algorithms/general_synthetic.py",
    "surface/benchmarks/mogym/adapter.py",
    "surface/cli/run_continuous_rl_ppo.py",
    "surface/cli/run_minecart_conditioned_surface.py",
    "surface/cli/run_minecart_gpi_preflight.py",
    "surface/solvers/minecart_gpi.py",
    "surface/transport/bernstein_moser.py",
    "surface/transport/density.py",
    "surface/transport/torch_moser.py",
    "external/morl-baselines/UPSTREAM_REVISION",
    "external/morl-baselines/LOCAL_COMPATIBILITY_PATCHES.md",
    "external/morl-baselines/UPSTREAM_SHA256SUMS",
    "external/morl-baselines/morl_baselines/multi_policy/gpi_pd/gpi_pd.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_optimizer(config: Mapping[str, Any], root: Path) -> tuple[dict[str, Any], Path]:
    item = config["optimizer_decision"]
    path = Path(str(item["path"]))
    path = path if path.is_absolute() else root / path
    decision = json.loads(path.read_text())
    required = str(item.get("required_status", "approved_for_conditioned_surface_preflight"))
    if decision.get("status") != required:
        warnings.warn(
            f"Minecart comparison status warning from {path}: required {required!r}, "
            f"found {decision.get('status')!r}; continuing under warning-only semantics",
            RuntimeWarning,
        )
    selected = str(decision["selected_algorithm"])
    rows = [row for row in decision["rows"] if row["algorithm"] == selected]
    if len(rows) != 1:
        raise RuntimeError("optimizer decision does not identify exactly one selected suite")
    if not rows[0].get("admission", {}).get("admitted", True):
        warnings.warn(
            "selected optimizer suite has legacy certificate warnings; continuing",
            RuntimeWarning,
        )
    suite = Path(rows[0]["suite"]).resolve()
    return decision, suite


def _official_front(gamma: float) -> np.ndarray:
    from surface.benchmarks.mogym.adapter import make_environment

    environment = make_environment("minecart")
    try:
        return np.asarray(environment.unwrapped.pareto_front(gamma=gamma), dtype=float)
    finally:
        environment.close()


def _distances(reference: np.ndarray, approximation: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((reference[:, None, :] - approximation[None, :, :]) ** 2, axis=2))


def _metrics(result, config: Mapping[str, Any], method: str, known: np.ndarray) -> tuple[dict[str, Any], dict[str, bool]]:
    returns = -np.asarray(result.objectives, dtype=float)
    indices = NonDominatedSorting().do(result.objectives, only_non_dominated_front=True)
    front = returns[indices]
    scale = np.maximum(np.ptp(known, axis=0), 1e-12)
    origin = np.min(known, axis=0)
    known_normalized = (known - origin) / scale
    front_normalized = (front - origin) / scale
    distances = _distances(known_normalized, front_normalized)
    nearest = np.argmin(distances, axis=1)
    counts = np.bincount(nearest, minlength=len(front))
    discrete_r_inf = float(np.max(np.abs(len(front) * counts / len(known) - 1.0)))
    probabilities = counts[counts > 0] / len(known)
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    entropy_evenness = 1.0 if len(front) <= 1 else entropy / math.log(len(front))
    raw_reference = np.asarray(config["evaluation"]["hypervolume_reference_point"], dtype=float)
    transport = _transport(result.metadata)
    slots = _solver_slots(result.metadata)
    metrics = {
        "method": method,
        "returned_policies": len(returns),
        "nondominated_policies": len(front),
        "duplicate_return_vectors": len(returns) - len(np.unique(np.round(returns, 8), axis=0)),
        "policies_collecting_ore": int(np.count_nonzero(np.any(returns[:, :2] > 1e-8, axis=1))),
        "maximum_ore_1": float(np.max(returns[:, 0])),
        "maximum_ore_2": float(np.max(returns[:, 1])),
        "objective_ranges": np.ptp(returns, axis=0).tolist(),
        "hypervolume": float(HV(ref_point=-raw_reference)(-front)),
        "hypervolume_reference_point_raw_returns": raw_reference.tolist(),
        "normalized_igd_to_official_front": float(np.mean(np.min(distances, axis=1))),
        "normalized_max_fill_to_official_front": float(np.max(np.min(distances, axis=1))),
        "normalized_mean_distance_to_official_front": float(np.mean(np.min(distances, axis=0))),
        "normalized_return_space_spacing": float(spacing(front_normalized)),
        "normalized_return_uniformity": uniformity(front_normalized) if len(front_normalized) >= 2 else None,
        "normalized_return_smooth_uniformity_eta20": smooth_uniformity(front_normalized, 20.0) if len(front_normalized) >= 2 else None,
        "official_front_size": len(known),
        "occupied_returned_voronoi_cells": int(np.count_nonzero(counts)),
        "occupied_returned_voronoi_fraction": float(np.count_nonzero(counts) / min(len(front), len(known))),
        "official_front_discrete_coverage_r_inf": discrete_r_inf,
        "official_front_discrete_entropy_evenness": entropy_evenness,
        "work": result.work.as_dict(),
        "solver_slots_recorded": len(slots),
        "policy_query_action_selection": "kl_soft_gpi" if float(config.get("policy_query", {}).get("kl_temperature", 0.0)) > 0.0 else "greedy_gpi",
        "kl_temperature": float(config.get("policy_query", {}).get("kl_temperature", 0.0)),
        "mean_action_entropy": float(np.mean([slot.get("mean_action_entropy", 0.0) for slot in slots])),
        "failed_solver_slots": sum(not bool(slot.get("solution_success")) for slot in slots),
        "transport": transport,
        "pf_area_residual": {
            "status": "not_available",
            "reason": "Minecart has no frozen independent continuous PF-area measure",
        },
    }
    thresholds = config["admission"]
    transport_ok = transport is None or (
        transport["minimum_orientation_ratio"] > 0.0
        and transport["maximum_face_drift"] <= float(thresholds["maximum_face_drift"])
        and transport["maximum_mass_defect"] <= float(thresholds["maximum_transport_mass_defect"])
        and transport.get("maximum_heldout_divergence_error", float("inf"))
        <= float(thresholds.get(
            "maximum_heldout_divergence_error", float("inf")
        ))
    )
    checks = {
        "finite_returns": bool(np.all(np.isfinite(returns))),
        "returned_count": len(returns) == int(config["expected_returned_policies"]),
        "solver_queries_successful": metrics["failed_solver_slots"] == 0,
        "nondominated_policy_count": len(front) >= int(thresholds["minimum_nondominated_policies"]),
        "ore_policy_count": metrics["policies_collecting_ore"] >= int(thresholds["minimum_ore_collecting_policies"]),
        "both_ores_recovered": metrics["maximum_ore_1"] > 0.0 and metrics["maximum_ore_2"] > 0.0,
        "transport_certificate": transport_ok,
    }
    return metrics, checks


def run(config: Mapping[str, Any], *, root: Path, source_root: Path) -> Path:
    resolved, root, source_root = resolve_config(config), root.resolve(), source_root.resolve()
    if resolved.get("benchmark") != "minecart_gpi_conditioned_surface":
        raise ValueError("runner requires benchmark=minecart_gpi_conditioned_surface")
    if list(resolved.get("methods", [])) != ["uniform", "surface"]:
        raise ValueError("registered comparison requires methods [uniform, surface]")
    decision, optimizer_suite = _selected_optimizer(resolved, root)
    optimizer_config = load_and_resolve(optimizer_suite / "config.resolved.yaml")
    model = optimizer_suite / "conditioned_model.tar"
    if not model.is_file():
        raise FileNotFoundError(model)
    output_root = root / str(resolved["output_root"])
    suite = output_root / "_suites" / str(resolved["suite_name"])
    suite.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(suite / "config.resolved.yaml", resolved)
    manifest = RunManifest.create(resolved, root=source_root, source_paths=SOURCE_PATHS)
    write_json_atomic(suite / "manifest.json", manifest.as_dict())
    environment = _make_env(int(optimizer_config["optimizer_seed"]))
    optimizer_config["training"]["device"] = str(resolved.get("device", "cuda"))
    agent = _agent(optimizer_config, environment)
    agent.load(str(model), load_replay_buffer=False)
    gamma = float(optimizer_config["training"]["gamma"])
    known = _official_front(gamma)
    rows, results = [], {}
    try:
        settings = _surface(resolved)
        expected = math.comb(settings.partitions + settings.objectives - 1, settings.objectives - 1)
        if expected != int(resolved["expected_returned_policies"]):
            raise ValueError("expected_returned_policies differs from the configured simplex mesh")
        for method in resolved["methods"]:
            run_dir = suite / method
            run_dir.mkdir()
            solver = FrozenMinecartGPISolver(
                agent=agent,
                gamma=gamma,
                evaluation_episodes=int(resolved["evaluation"]["episodes_per_weight"]),
                evaluation_seed_base=int(resolved["evaluation"]["seed_base"]),
                kl_temperature=float(resolved.get("policy_query", {}).get("kl_temperature", 0.0)),
            )
            started = time.perf_counter()
            result = run_uniform_shared(solver, settings) if method == "uniform" else run_surface_shared(solver, settings)
            metrics, checks = _metrics(result, resolved, method, known)
            metrics.update(
                wall_time_seconds=time.perf_counter() - started,
                selected_optimizer=decision["selected_algorithm"],
                optimizer_suite=str(optimizer_suite),
                optimizer_model_sha256=_sha256(model),
                claim_scope="single-seed frozen-conditioned-policy development; no PF-area claim",
            )
            metadata = {key: value for key, value in result.metadata.items() if not key.startswith("_")}
            write_npz_atomic(
                run_dir / "trace.npz",
                weights=result.weights,
                policy_query_weights=result.decisions,
                minimization_objectives=result.objectives,
                vector_returns=-result.objectives,
                official_reference_front=known,
            )
            write_json_atomic(run_dir / "metrics.json", metrics)
            write_json_atomic(run_dir / "method_metadata.json", metadata)
            certificate_warnings = [name for name, passed in checks.items() if not passed]
            if certificate_warnings:
                warnings.warn(
                    f"{method} completed with certificate warnings: {certificate_warnings}",
                    RuntimeWarning,
                )
            diagnostics = {
                "status": "completed",
                "warning_only": True,
                "all_checks_satisfied": not certificate_warnings,
                "certificate_warnings": certificate_warnings,
                "checks": checks,
            }
            write_json_atomic(run_dir / "diagnostics.json", diagnostics)
            write_json_atomic(
                run_dir / "admission.json",
                {
                    "admitted": not certificate_warnings,
                    "checks": checks,
                    "deprecated": True,
                    "note": (
                        "Compatibility alias only; diagnostics never reject, censor, "
                        "or replace completed output."
                    ),
                },
            )
            rows.append({"method": method, **diagnostics, **metrics})
            results[method] = metrics
            write_json_atomic(suite / "matrix_status.json", rows)
    finally:
        environment.close()
    uniform, surface = results["uniform"], results["surface"]
    comparison_checks = {
        "both_methods_without_certificate_warnings": all(
            row["all_checks_satisfied"] for row in rows
        ),
        "surface_discrete_coverage_not_worse": (
            surface["official_front_discrete_coverage_r_inf"]
            <= uniform["official_front_discrete_coverage_r_inf"] + 1e-12
        ),
        "surface_igd_not_worse": (
            surface["normalized_igd_to_official_front"]
            <= uniform["normalized_igd_to_official_front"] + 1e-12
        ),
        "surface_hv_within_tolerance": (
            surface["hypervolume"]
            >= (1.0 - float(resolved["admission"]["maximum_hv_fractional_loss"]))
            * uniform["hypervolume"]
        ),
    }
    comparison_warnings = [name for name, passed in comparison_checks.items() if not passed]
    if comparison_warnings:
        warnings.warn(
            f"Minecart comparison completed with warnings: {comparison_warnings}",
            RuntimeWarning,
        )
    summary = {
        "schema_version": "minecart-conditioned-surface-development-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "warning_only": True,
        "all_checks_satisfied": not comparison_warnings,
        "comparison_warnings": comparison_warnings,
        "checks": comparison_checks,
        "selected_optimizer": decision["selected_algorithm"],
        "optimizer_decision": str(Path(resolved["optimizer_decision"]["path"])),
        "rows": rows,
        "interpretation": (
            "matched frozen conditioned model and matched returned cardinality; "
            "evaluation work is reported separately and PF-area residual is unavailable"
        ),
    }
    write_json_atomic(suite / "summary.json", summary)
    write_json_atomic(
        suite / "decision.json",
        {
            "status": "completed",
            "warning_only": True,
            "all_checks_satisfied": not comparison_warnings,
            "comparison_warnings": comparison_warnings,
            "checks": comparison_checks,
            "note": "Diagnostics are warnings and do not reject or replace completed output.",
        },
    )
    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    print(run(load_and_resolve(args.config), root=args.root, source_root=args.source_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
