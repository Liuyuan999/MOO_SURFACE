"""Run Uniform and SURFACE on exact finite MO-Gymnasium MDP adapters."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
from pymoo.indicators.hv import HV

from surface.algorithms.general_synthetic import (
    GeneralSurfaceSettings,
    initial_weights,
    run_surface_shared,
    run_uniform_shared,
)
from surface.api.solver import SolverRequest
from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.common import (
    fill_distance, inverted_generational_distance, smooth_uniformity, spacing, uniformity,
)
from surface.geometry.simplex import triangular_lattice
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_text_atomic, write_yaml_atomic
from surface.runtime.config import config_digest, load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.solvers.mdp_policy import (
    KLMOPolicySolver,
    TorchPolicyGradientMOSolver,
    evaluate_policy,
)

Array = np.ndarray

SOURCE_PATHS = (
    "surface/algorithms/general_synthetic.py",
    "surface/api/method.py",
    "surface/api/solver.py",
    "surface/benchmarks/mogym/adapter.py",
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/run_finite_mdp.py",
    "surface/evaluation/common.py",
    "surface/geometry/reconstruction.py",
    "surface/geometry/simplex.py",
    "surface/runtime/artifacts.py",
    "surface/runtime/config.py",
    "surface/runtime/manifest.py",
    "surface/runtime/work.py",
    "surface/solvers/mdp.py",
    "surface/solvers/mdp_policy.py",
    "surface/transport/bernstein_moser.py",
    "surface/transport/density.py",
    "surface/transport/inverse_cdf.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _nondominated_max(points: Array) -> Array:
    values = np.asarray(points, dtype=float)
    keep = np.ones(len(values), dtype=bool)
    for index, point in enumerate(values):
        if keep[index]:
            dominated = np.all(values >= point, axis=1) & np.any(values > point, axis=1)
            if np.any(dominated):
                keep[index] = False
    return values[keep]


def _minimum_pair_distance(points: Array) -> float:
    values = np.asarray(points, dtype=float)
    if len(values) < 2:
        return math.inf
    distances = np.linalg.norm(values[:, None] - values[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return float(np.min(distances))


def _terminal_solver_diagnostics(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    terminal = metadata.get("terminal_solver_diagnostics")
    if isinstance(terminal, Mapping):
        return terminal
    diagnostics = metadata.get("solver_diagnostics", [])
    if diagnostics and isinstance(diagnostics[-1], Mapping):
        return diagnostics[-1]
    return {}


def _terminal_slots(metadata: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(_terminal_solver_diagnostics(metadata).get("slots", []))


def _chart_diagnostics(weights: Array, returns: Array, policies: Array, partitions: int) -> dict[str, Any]:
    count, objectives = returns.shape
    policy_rows = policies.reshape(count, -1, policies.shape[-1])
    output: dict[str, Any] = {
        "minimum_policy_probability": float(np.min(policy_rows)),
        "maximum_policy_row_sum_error": float(np.max(np.abs(policy_rows.sum(axis=2) - 1.0))),
        "minimum_pairwise_return_distance": _minimum_pair_distance(returns),
        "minimum_pairwise_policy_distance": _minimum_pair_distance(policies.reshape(count, -1)),
        "duplicate_return_vectors_tolerance_1e-10": int(sum(
            np.linalg.norm(returns[i] - returns[j]) <= 1e-10
            for i in range(count) for j in range(i)
        )),
    }
    if objectives == 2:
        order = np.argsort(weights[:, 0])
        weight_steps = np.diff(weights[order, 0])
        return_steps = np.linalg.norm(np.diff(returns[order], axis=0), axis=1)
        output.update({
            "minimum_chart_speed": float(np.min(return_steps / np.maximum(weight_steps, 1e-15))),
            "minimum_weight_step": float(np.min(weight_steps)),
        })
    elif objectives == 3:
        mesh = triangular_lattice(partitions)
        if len(mesh.uv) != count:
            raise ValueError("M=3 policy count does not match the triangular mesh")
        singular_values = []
        conditions = []
        for triangle in mesh.triangles:
            weight_edges = np.stack((
                weights[triangle[1]] - weights[triangle[0]],
                weights[triangle[2]] - weights[triangle[0]],
            ), axis=1)
            return_edges = np.stack((
                returns[triangle[1]] - returns[triangle[0]],
                returns[triangle[2]] - returns[triangle[0]],
            ), axis=1)
            _, weight_factor = np.linalg.qr(weight_edges, mode="reduced")
            local = return_edges @ np.linalg.inv(weight_factor)
            values = np.linalg.svd(local, compute_uv=False)
            singular_values.append(float(values[-1]))
            conditions.append(float(values[0] / max(values[-1], 1e-15)))
        output.update({
            "minimum_chart_tangent_singular_value": min(singular_values),
            "maximum_chart_tangent_condition": max(conditions),
            "chart_cells": int(len(mesh.triangles)),
        })
    return output


def _metrics(
    model,
    result,
    settings: GeneralSurfaceSettings,
    elapsed: float,
    evaluation_reference: Array,
) -> tuple[dict, bool, dict]:
    returns = -np.asarray(result.objectives, dtype=float)
    solver_diagnostics = _terminal_solver_diagnostics(result.metadata)
    slots = list(solver_diagnostics.get("slots", []))
    solver_name = str(solver_diagnostics.get("solver", "unknown"))
    return_scale = float(slots[0].get("return_scale", 1.0)) if slots else 1.0
    reference = np.asarray(evaluation_reference, dtype=float)
    official_reference = return_scale * np.asarray(model.known_pareto_front, dtype=float)
    lower, upper = reference.min(axis=0), reference.max(axis=0)
    span = np.maximum(upper - lower, 1e-12)
    normalized_reference = (reference - lower) / span
    nondominated = _nondominated_max(returns)
    # The target is the full smooth regularized-policy chart, including any
    # raw-return-dominated segment induced by the KL term. Official
    # unregularized-front diagnostics below still use only nondominated returns.
    normalized = (returns - lower) / span
    minimization = 1.0 - normalized
    policies = result.decisions.reshape(len(result.decisions), len(model.transitions), -1)
    chart = _chart_diagnostics(result.weights, returns, policies, settings.partitions)
    bellman_residuals = [float(slot["bellman_residual"]) for slot in slots if "bellman_residual" in slot]
    gradient_norms = [float(slot["gradient_norm"]) for slot in slots if "gradient_norm" in slot]
    max_bellman = max(bellman_residuals, default=0.0)
    max_gradient_norm = max(gradient_norms, default=0.0)
    max_discrepancy = max((float(slot["regularized_value_discrepancy"]) for slot in slots), default=math.inf)
    independent_evaluations = [evaluate_policy(model, policy) for policy in policies]
    max_linear_residual = max(
        (return_scale * float(item.linear_system_residual) for item in independent_evaluations),
        default=math.inf,
    )
    max_return_discrepancy = max(
        (float(np.max(np.abs(return_scale * item.initial_return - returns[index])))
         for index, item in enumerate(independent_evaluations)),
        default=math.inf,
    )
    nearest = np.linalg.norm(
        normalized_reference[:, None] - normalized[None, :], axis=2,
    ).min(axis=1)
    official_lower = official_reference.min(axis=0)
    official_span = np.maximum(official_reference.max(axis=0) - official_lower, 1e-12)
    normalized_official = (official_reference - official_lower) / official_span
    normalized_for_official = (nondominated - official_lower) / official_span
    official_nearest = np.linalg.norm(
        normalized_official[:, None] - normalized_for_official[None, :], axis=2,
    ).min(axis=1)
    metrics = {
        "evaluation_reference_source": "dense KL-regularized policy solution chart",
        "solver": solver_name,
        "evaluation_reference_points": int(len(reference)),
        "official_front_source": "official MO-Gymnasium environment.pareto_front(discount)",
        "official_front_points": int(len(official_reference)),
        "returned_points": int(len(returns)),
        "nondominated_points": int(len(nondominated)),
        "igd_normalized_return": inverted_generational_distance(normalized, normalized_reference),
        "fill_distance_normalized_return": fill_distance(normalized, normalized_reference),
        "maximum_policy_return_re_evaluation_discrepancy": max_return_discrepancy,
        "spacing_normalized_return": spacing(normalized),
        "uniformity_normalized_return": uniformity(normalized) if len(normalized) >= 2 else None,
        "smooth_uniformity_eta20_normalized_return": smooth_uniformity(normalized, 20.0) if len(normalized) >= 2 else None,
        "hypervolume_normalized_return": float(HV(ref_point=np.full(model.objectives, 1.1))(minimization)),
        "evaluation_reference_coverage_at_0p05": float(np.mean(nearest <= 0.05)),
        "official_front_igd_normalized_return": inverted_generational_distance(
            normalized_for_official, normalized_official,
        ),
        "official_front_coverage_at_0p05": float(np.mean(official_nearest <= 0.05)),
        "maximum_bellman_residual": max_bellman,
        "maximum_policy_gradient_norm": max_gradient_norm,
        "maximum_regularized_value_discrepancy": max_discrepancy,
        "maximum_policy_evaluation_linear_residual": max_linear_residual,
        "wall_time_seconds": elapsed,
        "work": result.work.as_dict(),
        "chart": chart,
    }
    expected_terminal_slots = len(returns) if result.metadata.get("algorithm") == "uniform" else len(returns) - model.objectives
    policy_gradient = solver_name == "linked_dst_policy_logit_adam"
    scalar_agreement_tolerance = 5e-5 if policy_gradient else 1e-8
    simplex_tolerance = 1e-6 if policy_gradient else 1e-10
    checks = {
        "finite_metrics": bool(all(np.isfinite(value) for key, value in metrics.items() if isinstance(value, float))),
        "evaluation_reference_present": len(reference) > 0,
        "official_front_present": len(official_reference) > 0,
        "terminal_slots_complete": len(slots) == expected_terminal_slots,
        "terminal_solver_successful": bool(slots) and all(bool(slot.get("solution_success")) for slot in slots),
        "regularized_value_agreement": max_discrepancy <= scalar_agreement_tolerance,
        "policy_evaluation_agreement": max_linear_residual <= 1e-10,
        "policy_return_re_evaluation_agreement": max_return_discrepancy <= 1e-10,
        "policy_simplex": chart["minimum_policy_probability"] >= -1e-12 and chart["maximum_policy_row_sum_error"] <= simplex_tolerance,
        "return_injectivity": chart["duplicate_return_vectors_tolerance_1e-10"] == 0,
    }
    if policy_gradient:
        checks["policy_update_budget_respected"] = all(
            1 <= int(slot["iterations"]) <= int(slot["configured_steps"])
            for slot in slots
        )
    else:
        checks["soft_bellman_residual"] = max_bellman <= 1e-8
    if model.objectives == 2:
        checks["chart_rank"] = chart["minimum_chart_speed"] > 1e-8
    else:
        checks["chart_rank"] = chart["minimum_chart_tangent_singular_value"] > 1e-8
    certificates = result.metadata.get("transport_certificates", [])
    if result.metadata.get("algorithm") == "surface" and model.objectives == 3:
        checks.update({
            "transport_certificates_present": bool(certificates),
            "positive_orientation": bool(certificates) and all(float(item["min_orientation_ratio"]) > 0.0 for item in certificates),
            "face_preservation": bool(certificates) and all(float(item["face_drift"]) <= 1e-10 for item in certificates),
            "transport_mass": bool(certificates) and all(float(item["mass_defect"]) <= 0.1 for item in certificates),
        })
    return metrics, all(checks.values()), checks


def _settings(config: Mapping[str, Any], objectives: int) -> GeneralSurfaceSettings:
    surface = config["surface"]
    transport = surface.get("transport", {})
    return GeneralSurfaceSettings(
        objectives=objectives,
        partitions=int(surface["partitions"]),
        rounds=int(surface["rounds"]),
        alpha=float(surface["alpha"]),
        delta=float(surface["delta"]),
        cache_level=int(surface.get("cache_level", 4)),
        reconstruction_stencil=int(surface.get("reconstruction_stencil", 18)),
        reconstruction_support_multiple=float(surface.get("reconstruction_support_multiple", 3.0)),
        inverse_cdf_grid_size=int(surface.get("inverse_cdf_grid_size", 1025)),
        transport_backend=str(transport.get("backend", "numpy")),
        transport_device=str(transport.get("device", "cuda")),
        transport_batch_size=int(transport.get("batch_size", 65536)),
        transport_degree=int(transport.get("degree", 3)),
        transport_collocation_points=int(transport.get("collocation_points", 256)),
        transport_flow_steps=int(transport.get("flow_steps", 12)),
        transport_regularization=float(transport.get("regularization", 1e-10)),
        transport_certificate_subdivisions=int(transport.get("certificate_subdivisions", 2)),
    )


def _make_solver(
    model,
    solver_config: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
):
    settings = {**solver_config, **(overrides or {})}
    kind = str(settings.get("kind", "exact_soft_value_iteration"))
    if kind == "exact_soft_value_iteration":
        return KLMOPolicySolver(
            model,
            temperature=float(settings["temperature"]),
            tolerance=float(settings.get("tolerance", 1e-10)),
            max_iterations=int(settings.get("max_iterations", 100_000)),
        )
    if kind == "linked_policy_logit_adam":
        return TorchPolicyGradientMOSolver(
            model,
            temperature=float(settings["temperature"]),
            learning_rate=float(settings.get("learning_rate", 0.02)),
            endpoint_learning_rate=float(settings.get("endpoint_learning_rate", 0.01)),
            inner_steps=int(settings.get("inner_steps", 100)),
            endpoint_steps=int(settings.get("endpoint_steps", 500)),
            tolerance=float(settings.get("tolerance", 1e-8)),
            device=str(settings.get("device", "cuda")),
        )
    raise ValueError(f"unknown finite-MDP solver kind: {kind}")


def run_suite(config: Mapping[str, Any], *, root: str | Path = ".") -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    if resolved.get("benchmark") != "finite_mdp_policy":
        raise ValueError("finite-MDP runner requires benchmark=finite_mdp_policy")
    environment = str(resolved["environment"])
    methods = list(resolved["methods"])
    if not methods or any(method not in {"uniform", "surface"} for method in methods):
        raise ValueError("methods must be a nonempty Uniform/SURFACE subset")
    seeds = list(resolved["seeds"])
    if not seeds:
        raise ValueError("at least one provenance seed is required")
    model = make_tabular_momdp(environment, discount=float(resolved["solver"]["discount"]))
    expected_objectives = {"deep_sea_treasure": 2, "resource_gathering": 3}[environment]
    if model.objectives != expected_objectives:
        raise RuntimeError("official environment objective dimension changed")
    settings = _settings(resolved, model.objectives)
    reference_config = resolved.get("evaluation_reference", {})
    reference_partitions = int(reference_config.get(
        "partitions", max(4 * settings.partitions, 20),
    ))
    if reference_partitions <= settings.partitions:
        raise ValueError("evaluation-reference partitions must exceed returned mesh partitions")
    reference_weights = initial_weights(
        model.objectives, reference_partitions, settings.delta,
    )
    reference_solver = _make_solver(model, resolved["solver"], reference_config)
    reference_result = reference_solver.solve(
        SolverRequest(weights=reference_weights, terminal=True),
    )
    reference_slots = list(reference_result.diagnostics["slots"])
    if not reference_slots or not all(slot["solution_success"] for slot in reference_slots):
        raise RuntimeError("dense KL-regularized evaluation reference did not converge")
    reference_returns = -np.asarray(reference_result.objectives, dtype=float)
    output_root = Path(resolved.get("output_root", "results"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    namespace = str(resolved.get("artifact_namespace", "finite_mdp_development"))
    suite = output_root / namespace / "_suites" / f"{_timestamp()}-{resolved['tag']}"
    suite.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(suite / "config.resolved.yaml", resolved)
    write_npz_atomic(suite / "known_front.npz", returns=model.known_pareto_front)
    write_npz_atomic(
        suite / "regularized_policy_reference.npz",
        weights=reference_weights,
        vector_returns=reference_returns,
    )
    write_json_atomic(suite / "regularized_policy_reference.json", {
        "source": "dense KL-regularized policy solution chart",
        "partitions": reference_partitions,
        "points": len(reference_returns),
        "delta": settings.delta,
        "solver_source_repository": resolved["solver"].get("source_repository"),
        "solver_source_commit": resolved["solver"].get("source_commit"),
        "configured_inner_steps": reference_config.get("inner_steps"),
        "configured_endpoint_steps": reference_config.get("endpoint_steps"),
        "temperature": float(resolved["solver"]["temperature"]),
        "solver": reference_result.diagnostics["solver"],
        "tolerance": float(reference_config.get(
            "tolerance", resolved["solver"].get("tolerance", 1e-8),
        )),
        "maximum_optimality_residual": max(float(
            slot.get("bellman_residual", slot.get("gradient_norm", 0.0))
        ) for slot in reference_slots),
        "maximum_regularized_value_discrepancy": max(
            float(slot["regularized_value_discrepancy"]) for slot in reference_slots
        ),
        "work": reference_result.work.as_dict(),
    })
    write_json_atomic(suite / "model.json", {
        "environment": model.name,
        "states": len(model.transitions),
        "actions": model.transitions.shape[1],
        "objectives": model.objectives,
        "initial_state": model.initial_state,
        "terminal_state": model.terminal_state,
        "discount": model.discount,
        "formulation_source": model.formulation_source,
        "official_source_file": model.source_file,
        "official_source_sha256": model.source_sha256,
        "known_front_points": len(model.known_pareto_front),
        "surface_partitions": settings.partitions,
        "returned_policy_slots": len(initial_weights(model.objectives, settings.partitions, settings.delta)),
        "pinned_corner_policies": model.objectives,
        "free_surface_probes": len(initial_weights(model.objectives, settings.partitions, settings.delta)) - model.objectives,
    })
    rows = []
    for method in methods:
        for seed in seeds:
            child = {
                "benchmark": environment,
                "implementation_status": str(resolved["implementation_status"]),
                "method": method,
                "objectives": model.objectives,
                "seed": int(seed),
                "source_suite": str(resolved["tag"]),
                "formulation_source": model.formulation_source,
                "solver_kind": str(resolved["solver"].get("kind", "exact_soft_value_iteration")),
                "solver_source_repository": resolved["solver"].get("source_repository"),
                "solver_source_commit": resolved["solver"].get("source_commit"),
            }
            run_dir = output_root / namespace / environment / f"m{model.objectives}" / method / f"{_timestamp()}-seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=False)
            write_yaml_atomic(run_dir / "config.resolved.yaml", child)
            write_text_atomic(run_dir / "config.sha256", config_digest(child) + "\n")
            write_json_atomic(run_dir / "manifest.json", RunManifest.create(
                child, root=root, source_paths=SOURCE_PATHS,
            ).as_dict())
            method_overrides = resolved.get("method_solver", {}).get(method, {})
            solver = _make_solver(
                model, resolved["solver"], method_overrides,
            )
            started = time.perf_counter()
            result = (
                run_uniform_shared(solver, settings)
                if method == "uniform" else run_surface_shared(solver, settings)
            )
            elapsed = time.perf_counter() - started
            returns = -result.objectives
            policies = result.decisions.reshape(len(result.decisions), len(model.transitions), -1)
            metrics, admitted, checks = _metrics(model, result, settings, elapsed, reference_returns)
            write_npz_atomic(
                run_dir / "trace.npz",
                weights=result.weights,
                policies=policies,
                vector_returns=returns,
                minimization_objectives=result.objectives,
            )
            write_json_atomic(run_dir / "metrics.json", metrics)
            write_json_atomic(run_dir / "admission.json", {
                "admitted": admitted, "checks": checks,
            })
            metadata = {key: value for key, value in result.metadata.items() if not key.startswith("_")}
            metadata.update({
                "deterministic_solver_seed_role": "provenance_only",
                "objective_orientation": "stored returns are maximized; algorithm objectives are their negatives",
                "solver_protocol": {
                    "kind": str(resolved["solver"].get("kind", "exact_soft_value_iteration")),
                    "source_repository": resolved["solver"].get("source_repository"),
                    "source_commit": resolved["solver"].get("source_commit"),
                    "method_overrides": method_overrides,
                },
            })
            state = result.metadata.get("_terminal_transport_state")
            if state is not None:
                write_npz_atomic(
                    run_dir / "terminal_transport_state.npz",
                    **{key: value for key, value in state.items() if key != "kind"},
                )
                metadata["terminal_transport_state"] = {
                    "artifact": "terminal_transport_state.npz", "kind": state["kind"],
                }
            write_json_atomic(run_dir / "method_metadata.json", metadata)
            rows.append({
                **child,
                "run_dir": str(run_dir),
                "status": "finite_mdp_development_passed_not_reportable",
                "admitted": admitted,
                "work": result.work.as_dict(),
            })
            write_json_atomic(suite / "matrix_status.json", rows)
    blockers = [
        {"method": row["method"], "seed": row["seed"], "run_dir": row["run_dir"]}
        for row in rows if not row["admitted"]
    ]
    decision = {
        "status": "approved" if not blockers else "blocked",
        "expected_cells": len(methods) * len(seeds),
        "admitted_cells": len(rows) - len(blockers),
        "blockers": blockers,
    }
    write_json_atomic(suite / "launch_decision.json", decision)
    write_json_atomic(suite / "summary.json", {
        "status": "finite_mdp_development_complete",
        "counts": dict(Counter(row["status"] for row in rows)),
        "cells": len(rows),
        "runs": rows,
    })
    lines = [
        "# Finite-MDP development report", "",
        f"Environment: `{environment}`", "",
        f"Decision: **{decision['status']}** ({decision['admitted_cells']}/{decision['expected_cells']} admitted)", "",
        f"Probe design: {len(initial_weights(model.objectives, settings.partitions, settings.delta))} returned policies = {len(initial_weights(model.objectives, settings.partitions, settings.delta)) - model.objectives} free probes + {model.objectives} pinned corners/endpoints.", "",
        "Primary metrics use the dense frozen KL-regularized policy chart; official unregularized-front diagnostics are stored separately. All policies are independently evaluated. No PF-area residual is claimed.", "",
        "| method | seed | admitted | normalized IGD | fill | HV | regularized-chart coverage@0.05 | max scalar re-evaluation discrepancy | min return distance |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        metrics = json.loads((Path(row["run_dir"]) / "metrics.json").read_text())
        lines.append(
            f"| {row['method']} | {row['seed']} | {row['admitted']} | "
            f"{metrics['igd_normalized_return']:.6g} | {metrics['fill_distance_normalized_return']:.6g} | "
            f"{metrics['hypervolume_normalized_return']:.6g} | {metrics['evaluation_reference_coverage_at_0p05']:.6g} | "
            f"{metrics['maximum_regularized_value_discrepancy']:.3g} | "
            f"{metrics['chart']['minimum_pairwise_return_distance']:.3g} |"
        )
    write_text_atomic(suite / "REPORT.md", "\n".join(lines) + "\n")
    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    arguments = parser.parse_args(argv)
    print(run_suite(load_and_resolve(arguments.config), root=Path.cwd()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
