"""Run one manuscript-protocol MO-Gym method against a frozen PF-area reference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Mapping
import warnings

import numpy as np

from surface.algorithms.general_synthetic import (
    GeneralSurfaceSettings, run_surface_shared, run_uniform_shared,
)
from surface.api.solver import SolverRequest
from surface.baselines.mogym_platemo import MOGymPlatEMOBaseline, MOGymPlatEMOSettings
from surface.baselines.pymoo_population import (
    PymooPopulationBaseline, PymooPopulationSettings,
)
from surface.baselines.umod_population import UMODPopulationBaseline, UMODSettings
from surface.benchmarks.mogym.policy_logits import MOGymPolicyLogitProblem
from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.mogym_pf_area import PFAreaReference, evaluate_pf_area_metrics
from surface.runtime.artifacts import (
    write_json_atomic, write_npz_atomic, write_yaml_atomic,
)
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.solvers.mdp_policy import KLMOPolicySolver, evaluate_policy

Array = np.ndarray
METHODS = {"surface", "uniform", "umod", "moead", "nsga3", "smsemoa", "moead_awa"}
SOURCE_PATHS = (
    "surface/algorithms/general_synthetic.py",
    "surface/baselines/pymoo_population.py",
    "surface/baselines/mogym_platemo.py",
    "surface/baselines/umod_population.py",
    "surface/benchmarks/mogym/adapter.py",
    "surface/benchmarks/mogym/policy_logits.py",
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/run_mogym_method.py",
    "surface/evaluation/mogym_pf_area.py",
    "surface/geometry/reconstruction.py",
    "surface/geometry/reconstruction_nd.py",
    "surface/solvers/mdp.py",
    "surface/solvers/mdp_policy.py",
    "surface/transport/bernstein_moser.py",
    "surface/transport/bernstein_moser_nd.py",
    "surface/transport/density.py",
    "surface/transport/density_nd.py",
    "surface/transport/inverse_cdf.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _load_reference(path: Path) -> tuple[PFAreaReference, Mapping[str, Any]]:
    artifact = path.resolve()
    if artifact.is_dir():
        artifact = artifact / "reference.npz"
    if not artifact.is_file():
        raise FileNotFoundError(f"PF-area reference artifact not found: {artifact}")
    with np.load(artifact) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    diagnostics_path = artifact.with_name("diagnostics.json")
    diagnostics = json.loads(diagnostics_path.read_text())
    reference = PFAreaReference(
        weights=arrays["weights"],
        vector_returns=arrays["vector_returns"],
        area_factors=arrays["area_factors"],
        scramble_ids=arrays["scramble_ids"].astype(int),
        bellman_residuals=arrays["bellman_residuals"],
        policy_evaluation_residuals=arrays["policy_evaluation_residuals"],
        samples_per_scramble=int(diagnostics["samples_per_scramble"]),
        scrambles=int(diagnostics["scrambles"]),
        seed=int(diagnostics["seed"]),
    )
    return reference, diagnostics


def _surface_settings(config: Mapping[str, Any], objectives: int) -> GeneralSurfaceSettings:
    settings = config["surface"]
    transport = settings.get("transport", {})
    return GeneralSurfaceSettings(
        objectives=objectives,
        partitions=int(settings["partitions"]),
        rounds=int(settings.get("rounds", 30)),
        alpha=float(settings.get("alpha", 0.3)),
        delta=float(settings.get("delta", 0.0)),
        cache_level=int(settings.get("cache_level", 4)),
        density_representation=str(settings.get("density_representation", "piecewise_linear_cache")),
        density_normalization_samples=int(settings.get("density_normalization_samples", 8192)),
        reconstruction_stencil=int(settings.get("reconstruction_stencil", 18)),
        reconstruction_support_multiple=float(
            settings.get("reconstruction_support_multiple", 3.0)
        ),
        inverse_cdf_grid_size=int(settings.get("inverse_cdf_grid_size", 4097)),
        density_cache_points=int(settings.get("density_cache_points", 2048)),
        transport_backend=str(transport.get("backend", "torch")),
        transport_device=str(transport.get("device", "cuda")),
        transport_batch_size=int(transport.get("batch_size", 8192)),
        transport_degree=int(transport.get("degree", 3)),
        transport_collocation_points=int(transport.get("collocation_points", 1024)),
        transport_flow_steps=int(transport.get("flow_steps", 32)),
        transport_regularization=float(transport.get("regularization", 1e-10)),
        transport_linear_solver=str(transport.get("linear_solver", "regularized_normal")),
        transport_collocation_scheme=str(transport.get("collocation_scheme", "sobol_interior")),
        transport_enforce_permutation_equivariance=bool(
            transport.get("enforce_permutation_equivariance", False)
        ),
        transport_face_fraction=float(transport.get("face_fraction", 0.35)),
        transport_face_concentration=float(transport.get("face_concentration", 0.25)),
        transport_lsqr_iteration_limit=(
            None if transport.get("lsqr_iteration_limit") is None
            else int(transport["lsqr_iteration_limit"])
        ),
        transport_lsqr_atol=float(transport.get("lsqr_atol", 1.0e-12)),
        transport_lsqr_btol=float(transport.get("lsqr_btol", 1.0e-12)),
        transport_certificate_subdivisions=int(
            transport.get("certificate_subdivisions", 2)
        ),
        transport_certificate_samples_low=int(
            transport.get("certificate_samples_low", 16)
        ),
        transport_certificate_samples_high=int(
            transport.get("certificate_samples_high", 32)
        ),
    )


def _population_result(
    method: str,
    model,
    config: Mapping[str, Any],
    *,
    seed: int,
    root: Path,
):
    population = config["population"]
    problem = MOGymPolicyLogitProblem.create(
        model,
        logit_bound=float(population.get("logit_bound", 6.0)),
        device=str(population.get("device", "cuda")),
        batch_size=int(population.get("batch_size", 256)),
    )
    common = dict(
        population_size=int(population["population_size"]),
        evaluation_budget=int(population["evaluation_budget"]),
        seed=seed,
        reference_partitions=int(config["surface"]["partitions"]),
        n_neighbors=int(population.get("n_neighbors", 3)),
        neighbor_mating_probability=float(
            population.get("neighbor_mating_probability", 0.3)
        ),
        crossover_probability=float(population.get("crossover_probability", 0.5)),
        crossover_eta=float(population.get("crossover_eta", 20.0)),
        crossover_offspring=int(population.get("crossover_offspring", 2)),
        mutation_probability=float(population.get("mutation_probability", 0.9)),
        mutation_eta=float(population.get("mutation_eta", 20.0)),
    )
    if method == "moead_awa":
        platemo = config.get("platemo", {})
        execution = (
            root / "results" / "mogym_v35" / "platemo_work"
            / model.name / f"seed{seed}-{_timestamp()}"
        )
        source_root = Path(platemo.get("source_root", "external/PlatEMO"))
        if not source_root.is_absolute():
            source_root = root / source_root
        settings = MOGymPlatEMOSettings(
            population_size=int(population["population_size"]),
            evaluation_budget=int(population["evaluation_budget"]),
            seed=seed,
            source_root=str(source_root),
            execution_directory=str(execution),
            matlab_executable=str(platemo.get("matlab_executable", "matlab")),
            git_executable=str(platemo.get("git_executable", "git")),
        )
        result = MOGymPlatEMOBaseline(settings).run(problem)
        policies = problem.decode(result.decisions)
        discrepancy = problem.verify(
            result.decisions, samples=min(5, len(result.decisions)),
        )
        return result, policies, discrepancy
    if method == "umod":
        umod = config.get("umod", {})
        settings = UMODSettings(
            **common,
            update_interval_generations=int(
                umod.get("update_interval_generations", 20)
            ),
            pfl_training_epochs=int(umod.get("pfl_training_epochs", 1000)),
            preference_update_steps=int(umod.get("preference_update_steps", 1000)),
            pfl_learning_rate=float(umod.get("pfl_learning_rate", 1e-3)),
            preference_learning_rate=float(
                umod.get("preference_learning_rate", 1e-3)
            ),
            torch_device=str(umod.get("torch_device", population.get("device", "cuda"))),
            wall_limit_seconds=(
                None if umod.get("wall_limit_seconds") is None
                else float(umod["wall_limit_seconds"])
            ),
            weight_epsilon=float(umod.get("weight_epsilon", 1e-4)),
        )
        result = UMODPopulationBaseline(settings, n_obj=model.objectives).run(problem)
    else:
        settings = PymooPopulationSettings(algorithm=method, **common)
        result = PymooPopulationBaseline(settings, n_obj=model.objectives).run(problem)
    policies = problem.decode(result.decisions)
    discrepancy = problem.verify(result.decisions, samples=min(5, len(result.decisions)))
    return result, policies, discrepancy


def run(
    config: Mapping[str, Any],
    *,
    root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "mogym_method":
        raise ValueError("runner requires benchmark=mogym_method")
    method = str(resolved["method"]).lower()
    if method not in METHODS:
        raise ValueError(f"unsupported MO-Gym method: {method}")
    environment = str(resolved["environment"])
    seed = int(resolved.get("seed", 7))
    model = make_tabular_momdp(environment, discount=float(resolved["gamma"]))
    reference, reference_diagnostics = _load_reference(
        root / Path(resolved["reference_artifact"])
        if not Path(resolved["reference_artifact"]).is_absolute()
        else Path(resolved["reference_artifact"])
    )
    if reference.vector_returns.shape[1] != model.objectives:
        raise ValueError("PF-area reference objective dimension mismatch")
    settings = _surface_settings(resolved, model.objectives)
    expected_count = int(resolved["returned_count"])
    if len(reference.weights) != int(reference_diagnostics["total_samples"]):
        raise RuntimeError("PF-area reference diagnostics disagree with artifact")

    started = time.perf_counter()
    if method in {"uniform", "surface"}:
        solver = KLMOPolicySolver(
            model,
            temperature=float(resolved["beta"]),
            tolerance=float(resolved.get("tolerance", 1e-11)),
            max_iterations=int(resolved.get("max_iterations", 100_000)),
        )
        result = (
            run_uniform_shared(solver, settings)
            if method == "uniform" else run_surface_shared(solver, settings)
        )
        policies = result.decisions.reshape(
            len(result.decisions), len(model.transitions), -1,
        )
        population_discrepancy = 0.0
    else:
        result, policies, population_discrepancy = _population_result(
            method, model, resolved, seed=seed, root=root,
        )
    elapsed = time.perf_counter() - started
    returns = np.asarray([
        evaluate_policy(model, policy).initial_return for policy in policies
    ])
    stored_returns = -np.asarray(result.objectives, dtype=float)
    return_discrepancy = float(np.max(np.abs(returns - stored_returns)))
    metrics, masses = evaluate_pf_area_metrics(returns, reference, model=model)
    metrics.update({
        "method": method,
        "environment": environment,
        "returned_policies": int(len(returns)),
        "maximum_return_re_evaluation_discrepancy": return_discrepancy,
        "maximum_gpu_cpu_population_discrepancy": population_discrepancy,
        "wall_time_seconds": elapsed,
        "work": result.work.as_dict(),
        "reference_artifact": str(Path(resolved["reference_artifact"])),
    })
    terminal = result.metadata.get("terminal_solver_diagnostics", {})
    slots = terminal.get("slots", []) if isinstance(terminal, Mapping) else []
    if slots:
        metrics["maximum_terminal_bellman_residual"] = max(
            float(slot["bellman_residual"]) for slot in slots
        )
    certificates = result.metadata.get("transport_certificates", [])
    if certificates:
        metrics["transport"] = {
            "rounds": len(certificates),
            "minimum_orientation_ratio": min(
                float(item["min_orientation_ratio"]) for item in certificates
            ),
            "maximum_face_drift": max(
                float(item["face_drift"]) for item in certificates
            ),
            "maximum_mass_defect": max(
                float(item["mass_defect"]) for item in certificates
            ),
            "maximum_condition": max(
                float(item["max_cell_condition"]) for item in certificates
            ),
            "maximum_low_high_mass_disagreement": max(
                float(item.get("mass_refinement_disagreement", 0.0))
                for item in certificates
            ),
        }

    output_root = Path(resolved.get("output_root", "results/mogym_v35/methods"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / environment / f"m{model.objectives}" / method / f"{_timestamp()}-seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(run_dir / "config.resolved.yaml", resolved)
    write_json_atomic(run_dir / "manifest.json", RunManifest.create(
        resolved, root=source_root, source_paths=SOURCE_PATHS,
    ).as_dict())
    write_npz_atomic(
        run_dir / "trace.npz",
        weights=np.asarray(result.weights),
        policies=policies,
        vector_returns=returns,
        minimization_objectives=-returns,
        voronoi_masses=masses,
    )
    write_json_atomic(run_dir / "metrics.json", metrics)
    metadata = {
        key: value for key, value in result.metadata.items()
        if not key.startswith("_")
    }
    write_json_atomic(run_dir / "method_metadata.json", metadata)
    transport_ok = not certificates or (
        metrics["transport"]["minimum_orientation_ratio"] > 0.0
        and metrics["transport"]["maximum_face_drift"] <= 1e-8
    )
    checks = {
        "finite_metrics": bool(all(
            np.isfinite(value) for value in metrics.values()
            if isinstance(value, float)
        )),
        "returned_count": len(returns) == expected_count,
        "independent_return_agreement": return_discrepancy <= 1e-8,
        "gpu_cpu_population_agreement": population_discrepancy <= 1e-8,
        "reference_admitted": bool(
            reference_diagnostics["maximum_bellman_residual"]
            <= float(resolved.get("tolerance", 1e-11))
        ),
        "transport_orientation_and_faces": transport_ok,
    }
    if slots:
        checks["terminal_exact"] = all(
            bool(slot["solution_success"]) for slot in slots
        )
    certificate_warnings = [
        name for name, satisfied in checks.items() if not satisfied
    ]
    all_checks_satisfied = not certificate_warnings
    if certificate_warnings:
        warnings.warn(
            f"{environment} {method} seed {seed} diagnostic warnings: "
            f"{', '.join(certificate_warnings)}; output retained",
            RuntimeWarning,
        )
    diagnostics = {
        "status": "completed",
        "warning_only": True,
        "certificate_warnings": certificate_warnings,
        "all_checks_satisfied": all_checks_satisfied,
        "checks": checks,
        "note": "Mass residual and condition are recorded diagnostics, not censoring gates.",
    }
    write_json_atomic(run_dir / "diagnostics.json", diagnostics)
    write_json_atomic(
        run_dir / "admission.json",
        {
            "admitted": all_checks_satisfied,
            "checks": checks,
            "deprecated": True,
            "compatibility_note": (
                "Legacy diagnostic alias only; this value never rejects, "
                "censors, or replaces a completed output. Read diagnostics.json."
            ),
        },
    )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--method", choices=sorted(METHODS))
    arguments = parser.parse_args(argv)
    config = load_and_resolve(arguments.config)
    if arguments.method is not None:
        config = {**config, "method": arguments.method}
    print(run(
        config,
        root=arguments.root,
        source_root=arguments.source_root,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
