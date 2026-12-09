"""Run the five newly integrated baselines plus Uniform/SURFACE on one matrix."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import math
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping

from pymoo.indicators.hv import HV
import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from surface.algorithms.general_synthetic import (
    GeneralSurfaceSettings,
    UnsupportedSurfaceDimension,
    run_riesz_weights_shared,
    run_surface_shared,
    run_uniform_shared,
)
from surface.baselines.gahss_subset import GAHSSSettings, GAHSSSubsetBaseline
from surface.baselines.platemo_population import PlatEMOPopulationBaseline, PlatEMOSettings
from surface.baselines.pymoo_population import PymooPopulationBaseline, PymooPopulationSettings
from surface.baselines.source_lock import ExternalBaselineBlocked
from surface.evaluation.common import (
    fill_distance, inverted_generational_distance, smooth_uniformity, spacing, uniformity,
)
from surface.evaluation.stress_metrics import (
    componentwise_set_metrics,
    degenerate_front_metrics,
    disconnected_component_labels,
)
from surface.evaluation.reference_fronts import (
    canonical_reference_front, engineering_metric_contract,
    metric_objectives, reference_hypervolume_point,
)
from surface.evaluation.synthetic_pf_area import (
    PFMetricUnavailable,
    native_pf_area_certificate,
    pf_area_pointset_certificate,
    pf_area_voronoi_certificate,
)
from surface.baselines.umod_population import UMODPopulationBaseline, UMODSettings
from surface.benchmarks.objective import make_objective_problem
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_text_atomic, write_yaml_atomic
from surface.runtime.config import config_digest, load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.solvers.synthetic_tchebysheff import (
    SyntheticFullRayTchebysheffSolver,
    SyntheticTchebysheffSettings,
)

METHODS = (
    "deagng", "lmpfe", "subset", "nsga3", "smsemoa", "moead",
    "moead_awa", "umod", "uniform", "riesz_weights", "surface",
)
SOURCE_PATHS = (
    "surface/api/method.py",
    "surface/api/problem.py",
    "surface/api/solver.py",
    "surface/algorithms/general_synthetic.py",
    "surface/baselines/external.py",
    "surface/baselines/gahss_subset.py",
    "surface/baselines/platemo_population.py",
    "surface/baselines/pymoo_population.py",
    "surface/evaluation/reference_fronts.py",
    "surface/evaluation/common.py",
    "surface/evaluation/stress_metrics.py",
    "surface/evaluation/pf_area.py",
    "surface/evaluation/synthetic_pf_area.py",
    "surface/transport/torch_moser.py",
    "surface/geometry/reconstruction_nd.py",
    "surface/geometry/simplex_m4.py",
    "surface/transport/bernstein_moser_m4.py",
    "surface/transport/density_m4.py",
    "surface/transport/cuda_certificate_m4.py",
    "surface/baselines/source_lock.py",
    "surface/baselines/umod_population.py",
    "surface/benchmarks/engineering/reproblem.py",
    "surface/benchmarks/engineering/reproblem_extended.py",
    "surface/benchmarks/objective.py",
    "surface/benchmarks/synthetic/objective.py",
    "surface/cli/run_priority_smoke.py",
    "surface/geometry/reconstruction.py",
    "surface/geometry/simplex.py",
    "surface/runtime/artifacts.py",
    "surface/runtime/config.py",
    "surface/runtime/manifest.py",
    "surface/runtime/work.py",
    "surface/solvers/synthetic_tchebysheff.py",
    "surface/transport/bernstein_moser.py",
    "surface/transport/density.py",
    "surface/transport/inverse_cdf.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _positive(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _dimension(mapping: Mapping[str, Any], n_obj: int, name: str) -> int:
    if not isinstance(mapping, Mapping) or str(n_obj) not in mapping:
        raise ValueError(f"{name} must define M={n_obj}")
    return _positive(mapping[str(n_obj)], f"{name}.{n_obj}")


def _matrix(config: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    rows = []
    for entry in config.get("problems", []):
        for objectives in entry["objectives"]:
            rows.append((str(entry["name"]).lower(), _positive(objectives, "objectives"), _positive(entry["decision_variables"], "decision_variables")))
    expected = {"zdt1", "zdt2", "zdt3", "zdt4", "zdt6", "dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6", "dtlz7"}
    if config.get("require_complete_catalog") and {row[0] for row in rows} != expected:
        raise ValueError("the required complete ZDT/DTLZ catalog is not present")
    return rows


def _operators(config: Mapping[str, Any]) -> Mapping[str, Any]:
    operators = config.get("operators")
    if not isinstance(operators, Mapping):
        raise ValueError("operators must be explicitly configured")
    return operators


def _pymoo_settings(config, algorithm, n_obj, population, budget, seed, partitions):
    op = _operators(config)
    return PymooPopulationSettings(
        algorithm=algorithm,
        population_size=population,
        evaluation_budget=budget,
        seed=seed,
        reference_partitions=partitions,
        n_neighbors=_positive(op["moead_neighbors"], "moead_neighbors"),
        neighbor_mating_probability=float(op["moead_neighbor_mating_probability"]),
        crossover_probability=float(op["sbx_probability"]),
        crossover_eta=float(op["sbx_eta"]),
        crossover_offspring=_positive(op["offspring"], "offspring"),
        mutation_probability=float(op["pm_probability"]),
        mutation_eta=float(op["pm_eta"]),
    )


def _source(config: Mapping[str, Any], key: str, environment: str, root: Path) -> str:
    external = config.get("external_sources")
    if not isinstance(external, Mapping):
        raise ValueError("external_sources must be configured")
    raw = os.environ.get(environment, external.get(key))
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"missing external source path for {key}")
    path = Path(raw)
    return str(path if path.is_absolute() else root / path)

def _require_prerequisite_decisions(config: Mapping[str, Any], root: Path) -> None:
    requirements = config.get("prerequisite_decisions", [])
    if not isinstance(requirements, list):
        raise ValueError("prerequisite_decisions must be a list")
    for requirement in requirements:
        if not isinstance(requirement, Mapping):
            raise ValueError("each prerequisite decision must be a mapping")
        raw_path = requirement.get("path")
        required_status = requirement.get("required_status", "approved")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("prerequisite decision path must be nonempty")
        path = Path(raw_path)
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise ValueError(f"required launch decision is missing: {path}")
        with path.open() as handle:
            decision = json.load(handle)
        if decision.get("status") != required_status:
            raise ValueError(
                f"launch blocked by {path}: required status {required_status!r}, "
                f"found {decision.get('status')!r}"
            )


def _method(config, method, problem, n_obj, population, budget, partitions, seed, run_dir, root):
    if method in {"nsga3", "smsemoa", "moead"}:
        return PymooPopulationBaseline(_pymoo_settings(
            config, method, n_obj, population, budget, seed, partitions,
        ), n_obj=n_obj).run(problem)
    if method in {"deagng", "lmpfe", "moead_awa"}:
        platemo = config["platemo"]
        external_population = _dimension(platemo["population_sizes"], n_obj, "platemo.population_sizes")
        external_budget = _dimension(platemo["evaluation_budgets"], n_obj, "platemo.evaluation_budgets")
        return PlatEMOPopulationBaseline(PlatEMOSettings(
            algorithm=method,
            population_size=external_population,
            evaluation_budget=external_budget,
            seed=seed,
            source_root=_source(config, "platemo", "PLATEMO_ROOT", root),
            execution_directory=str(run_dir / "external"),
        )).run(problem)
    if method == "subset":
        subset = config["subset"]
        candidate_partitions = _dimension(subset["candidate_partitions"], n_obj, "candidate_partitions")
        candidate_population = math.comb(candidate_partitions + n_obj - 1, n_obj - 1)
        candidate_budget = _dimension(subset["candidate_evaluation_budgets"], n_obj, "candidate_evaluation_budgets")
        candidate = _pymoo_settings(
            config, "nsga3", n_obj, candidate_population, candidate_budget, seed, candidate_partitions,
        )
        settings = GAHSSSettings(
            selected_size=population,
            reference_multiplier=float(subset["reference_multiplier"]),
            source_root=_source(config, "gahss", "GAHSS_ROOT", root),
            execution_directory=str(run_dir / "external"),
            candidate=candidate,
        )
        return GAHSSSubsetBaseline(settings, n_obj=n_obj).run(problem)
    if method == "umod":
        op, umod = _operators(config), config["umod"]
        settings = UMODSettings(
            population_size=population,
            evaluation_budget=budget,
            seed=seed,
            reference_partitions=partitions,
            update_interval_generations=_positive(umod["update_interval_generations"], "update interval"),
            pfl_training_epochs=_positive(umod["pfl_training_epochs"], "PFL epochs"),
            preference_update_steps=_positive(umod["preference_update_steps"], "preference steps"),
            pfl_learning_rate=float(umod["pfl_learning_rate"]),
            preference_learning_rate=float(umod["preference_learning_rate"]),
            n_neighbors=_positive(op["moead_neighbors"], "neighbors"),
            neighbor_mating_probability=float(op["moead_neighbor_mating_probability"]),
            crossover_probability=float(op["sbx_probability"]),
            crossover_eta=float(op["sbx_eta"]),
            crossover_offspring=_positive(op["offspring"], "offspring"),
            mutation_probability=float(op["pm_probability"]),
            mutation_eta=float(op["pm_eta"]),
        )
        return UMODPopulationBaseline(settings, n_obj=n_obj).run(problem)
    surface = config["shared_scalarized"]
    scalar = surface["solver"]
    scale_mapping = scalar.get("objective_scale_by_dimension", {})
    scale_values = scale_mapping.get(str(n_obj)) if isinstance(scale_mapping, Mapping) else None
    if scale_values is None:
        if problem.spec.family == "engineering":
            raise ValueError("engineering scalarized runs require objective_scale_by_dimension")
        scale_values = [1.0] * n_obj

    solver_settings = SyntheticTchebysheffSettings(
        reference_point=tuple(float(value) for value in scalar["reference_point_by_dimension"][str(n_obj)]),
        weight_margin=float(surface["delta"]),
        seed=seed,
        objective_scale=tuple(float(value) for value in scale_values),
        differential_evolution_maxiter=int(scalar["differential_evolution_maxiter"]),
        differential_evolution_popsize=_positive(scalar["differential_evolution_popsize"], "DE popsize"),
        local_maxiter=_positive(scalar["local_maxiter"], "local maxiter"),
        tolerance=float(scalar["tolerance"]),
        parallel_workers=_positive(scalar.get("parallel_workers", 1), "parallel workers"),
    )
    method_settings = GeneralSurfaceSettings(
        objectives=n_obj,
        partitions=partitions,
        rounds=int(surface["rounds"]),
        alpha=float(surface["alpha"]),
        delta=float(surface["delta"]),
        cache_level=_positive(surface["cache_level"], "cache level"),
        density_representation=str(surface.get("density_representation", "piecewise_linear_cache")),
        density_normalization_samples=_positive(
            surface.get("density_normalization_samples", 8192), "density normalization samples",
        ),
        reconstruction_stencil=_positive(surface["reconstruction_stencil"], "stencil"),
        reconstruction_kind=str(surface.get("reconstruction_kind", "vector_wendland_p2")),
        transport_degree=_positive(surface["transport"]["degree"], "transport degree"),
        transport_collocation_points=_positive(surface["transport"]["collocation_points"], "collocation points"),
        transport_flow_steps=_positive(surface["transport"]["flow_steps"], "flow steps"),
        transport_regularization=float(surface["transport"].get("regularization", 1e-10)),
        transport_linear_solver=str(surface["transport"].get("linear_solver", "regularized_normal")),
        transport_collocation_scheme=str(surface["transport"].get("collocation_scheme", "sobol_interior")),
        transport_enforce_s4=bool(surface["transport"].get("enforce_s4", False)),
        transport_lsqr_atol=float(surface["transport"].get("lsqr_atol", 1.0e-12)),
        transport_lsqr_btol=float(surface["transport"].get("lsqr_btol", 1.0e-12)),
        transport_certificate_subdivisions=_positive(surface["transport"]["certificate_subdivisions"], "certificate subdivisions"),
        transport_certificate_samples_low=_positive(
            surface["transport"].get("certificate_samples_low", 16), "certificate samples low",
        ),
        transport_certificate_samples_high=_positive(
            surface["transport"].get("certificate_samples_high", 32), "certificate samples high",
        ),
        inverse_cdf_grid_size=_positive(surface["inverse_cdf_grid_size"], "inverse CDF grid"),
        transport_backend=str(surface["transport"].get("backend", "numpy")),
        transport_device=str(surface["transport"].get("device", "cuda")),
        transport_batch_size=_positive(surface["transport"].get("batch_size", 65536), "transport batch size"),
    )
    solver = SyntheticFullRayTchebysheffSolver(problem, solver_settings)
    if method == "uniform":
        return run_uniform_shared(solver, method_settings)
    if method == "riesz_weights":
        return run_riesz_weights_shared(solver, method_settings, seed=seed)
    runtime = config.get("runtime", {})
    checkpoint_dir = None
    if bool(runtime.get("round_checkpointing", False)) and n_obj == 4:
        checkpoint_root = Path(runtime.get(
            "checkpoint_root", "results/restartable_surface_checkpoints",
        ))
        if not checkpoint_root.is_absolute():
            checkpoint_root = root / checkpoint_root
        checkpoint_dir = checkpoint_root / (
            f"{config.get('tag', 'surface')}-{problem.spec.name}-m{n_obj}-{method}-seed{seed}"
        )
    return run_surface_shared(
        solver, method_settings, checkpoint_dir=checkpoint_dir,
        resume=bool(runtime.get("resume", True)),
        heartbeat_seconds=float(runtime.get("heartbeat_seconds", 60.0)),
    )


def _metrics(
    result, problem, elapsed, reference, hv_reference, status,
    evaluation=None, reference_metadata=None,
):
    evaluation = {} if evaluation is None else evaluation
    reference_metadata = {} if reference_metadata is None else reference_metadata
    nondominated = NonDominatedSorting().do(result.objectives, only_non_dominated_front=True)
    front = metric_objectives(problem, result.objectives[nondominated], reference_metadata)
    metrics = {
        "status": status,
        "benchmark": problem.spec.name,
        "objectives": problem.spec.objectives,
        "decision_variables": problem.n_var,
        "returned_points": len(result.objectives),
        "nondominated_points": int(len(nondominated)),
        "duplicate_objective_vectors": int(len(result.objectives) - len(np.unique(result.objectives, axis=0))),
        "objective_minima": np.min(result.objectives, axis=0).tolist(),
        "metric_coordinate_system": reference_metadata.get("metric_normalization", "raw_objectives"),
        "objective_maxima": np.max(result.objectives, axis=0).tolist(),
        "work": result.work.as_dict(),
        "wall_time_seconds": elapsed,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "compatibility_label": problem.spec.notes.removeprefix("Compatibility classification: ").removesuffix("."),
        "reference_points": len(reference),
        "reference_source": reference_metadata.get("source", problem.spec.reference_source),
        "igd": inverted_generational_distance(front, reference),
        "fill_distance": fill_distance(front, reference),
        "spacing": spacing(front),
        "uniformity": uniformity(front) if len(front) >= 2 else None,
        "smooth_uniformity_eta20": smooth_uniformity(front, 20.0) if len(front) >= 2 else None,
        "hypervolume": float(HV(ref_point=hv_reference)(front)),
        "hypervolume_reference_point": hv_reference.tolist(),
    }
    try:
        metrics["pf_area_voronoi"] = pf_area_voronoi_certificate(
            problem.spec.name, result.objectives,
            low_samples=int(evaluation.get("pf_area_voronoi_samples_low", 8192)),
            high_samples=int(evaluation.get("pf_area_voronoi_samples_high", 32768)),
        )
    except PFMetricUnavailable as error:
        metrics["pf_area_voronoi"] = {
            "status": "not_applicable",
            "reason": str(error),
        }

    try:
        metrics["pf_area_pointset"] = pf_area_pointset_certificate(
            problem.spec.name, result.objectives,
            low_samples=int(evaluation.get("pf_area_voronoi_samples_low", 8192)),
            high_samples=int(evaluation.get("pf_area_voronoi_samples_high", 32768)),
        )
    except PFMetricUnavailable as error:
        metrics["pf_area_pointset"] = {
            "status": "not_applicable", "reason": str(error),
        }

    algorithm = result.metadata.get("algorithm")
    if algorithm in {"surface", "uniform"}:
        try:
            metrics["native_pf_area"] = native_pf_area_certificate(
                problem.spec.name,
                result.weights,
                transport_map=result.metadata.get("_terminal_transport_map"),
                low_resolution=int(evaluation.get("pf_area_native_resolution_low", 8)),
                high_resolution=int(evaluation.get("pf_area_native_resolution_high", 16)),
            )
        except PFMetricUnavailable as error:
            metrics["native_pf_area"] = {
                "status": "not_applicable",
                "reason": str(error),
            }
        except ValueError as error:
            metrics["native_pf_area"] = {
                "status": "evaluation_failed",
                "reason": str(error),
            }
    checkpoints = result.metadata.get("convergence_checkpoints", [])
    if checkpoints:
        metrics["convergence_checkpoints"] = []
        for checkpoint in checkpoints:
            checkpoint_objectives = np.asarray(checkpoint["objectives"], dtype=float)
            checkpoint_nondominated = NonDominatedSorting().do(
                checkpoint_objectives, only_non_dominated_front=True,
            )
            checkpoint_front = metric_objectives(problem, checkpoint_objectives[checkpoint_nondominated], reference_metadata)
            try:
                checkpoint_pf_area = pf_area_pointset_certificate(
                    problem.spec.name,
                    checkpoint_objectives,
                    low_samples=int(evaluation.get("pf_area_voronoi_samples_low", 8192)),
                    high_samples=int(evaluation.get("pf_area_voronoi_samples_high", 32768)),
                )
            except PFMetricUnavailable as error:
                checkpoint_pf_area = {"status": "not_applicable", "reason": str(error)}
            metrics["convergence_checkpoints"].append({
                "round": int(checkpoint["round"]),
                "pf_area_pointset": checkpoint_pf_area,
                "phase": str(checkpoint["phase"]),
                "cumulative_wall_time_seconds": float(checkpoint["cumulative_wall_time_seconds"]),
                "nondominated_points": int(len(checkpoint_nondominated)),
                "igd": inverted_generational_distance(checkpoint_front, reference),
                "fill_distance": fill_distance(checkpoint_front, reference),
                "spacing": spacing(checkpoint_front),
                "uniformity": uniformity(checkpoint_front) if len(checkpoint_front) >= 2 else None,
                "smooth_uniformity_eta20": smooth_uniformity(checkpoint_front, 20.0) if len(checkpoint_front) >= 2 else None,
                "hypervolume": float(HV(ref_point=hv_reference)(checkpoint_front)),
            })
    stress = evaluation.get("stress", {})
    if problem.spec.name in {"zdt3", "dtlz7"}:
        metrics["stress_evaluation"] = {
            "classification": "disconnected_front_outside_single_chart_theory",
            **componentwise_set_metrics(
                front,
                reference,
                disconnected_component_labels(problem.spec.name, reference),
                coverage_tolerance=float(stress.get("component_coverage_tolerance", 0.05)),
            ),
        }
        reason = "disconnected PF: component-wise set metrics replace a single-chart PF-area residual"
        metrics["pf_area_voronoi"] = {"status": "not_applicable", "reason": reason}
        metrics["pf_area_pointset"] = {"status": "not_applicable", "reason": reason}
        if algorithm in {"surface", "uniform"}:
            metrics["native_pf_area"] = {"status": "not_applicable", "reason": reason}
    elif problem.spec.name in {"dtlz5", "dtlz6"} and problem.spec.objectives > 2:
        metrics["stress_evaluation"] = {
            "classification": "intrinsic_dimension_below_ambient_pf_dimension",
            **degenerate_front_metrics(
                front,
                reference,
                intrinsic_dimension=1,
                neighbors=int(stress.get("intrinsic_neighbors", 12)),
                relative_threshold=float(stress.get("intrinsic_relative_threshold", 0.08)),
            ),
        }
        reason = "one-dimensional PF in M>2: no ambient (M-1)-dimensional PF-area residual"
        metrics["pf_area_voronoi"] = {"status": "not_applicable", "reason": reason}
        metrics["pf_area_pointset"] = {"status": "not_applicable", "reason": reason}
        if algorithm in {"surface", "uniform"}:
            metrics["native_pf_area"] = {"status": "not_applicable", "reason": reason}
    return metrics


def run_suite(
    config: Mapping[str, Any], *, root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    provenance_root = root if source_root is None else Path(source_root).resolve()
    _require_prerequisite_decisions(resolved, root)
    output_root = Path(resolved.get("output_root", "results"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    methods = resolved.get("methods")
    if not isinstance(methods, list) or not methods or any(method not in METHODS for method in methods):
        raise ValueError(f"methods must be a nonempty subset of {METHODS}")
    seeds = resolved.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be nonempty")
    namespace = str(resolved.get("artifact_namespace", "baseline_smoke"))
    campaign_status = str(resolved.get("cell_status", "smoke_passed_not_reportable"))
    blocked_status = str(resolved.get("blocked_status", "smoke_blocked"))
    failed_status = str(resolved.get("failed_status", "smoke_failed"))
    suite = output_root / namespace / "_suites" / f"{_timestamp()}-{resolved.get('tag', 'priority-smoke')}"
    suite.mkdir(parents=True, exist_ok=False)
    (suite / "references").mkdir()
    write_yaml_atomic(suite / "config.resolved.yaml", resolved)
    suite_manifest = RunManifest.create(
        resolved, root=provenance_root, source_paths=SOURCE_PATHS,
    )
    write_json_atomic(suite / "manifest.json", suite_manifest.as_dict())
    rows = []
    for name, n_obj, n_var in _matrix(resolved):
        partitions = _dimension(resolved["reference_partitions"], n_obj, "reference_partitions")
        population = math.comb(partitions + n_obj - 1, n_obj - 1)
        budget = _dimension(resolved["evaluation_budgets"], n_obj, "evaluation_budgets")
        problem_kwargs = {}
        if name in {"re21", "re22", "re33", "re37", "re41", "re42"}:
            problem_kwargs["reproblems_root"] = _source(
                resolved, "reproblems", "REPROBLEMS_ROOT", root,
            )
        problem = make_objective_problem(name, n_obj=n_obj, n_var=n_var, **problem_kwargs)
        reference, reference_metadata = canonical_reference_front(
            problem, partitions=int(resolved.get("reference_front_partitions", 24)),
        )
        if problem.spec.family == "engineering":
            policy = str(resolved.get("protocol", {}).get("metric_normalization", "official_ideal_nadir_affine"))
            reference_metadata = {
                **reference_metadata,
                **engineering_metric_contract(problem, reference, policy),
            }
        metric_reference = metric_objectives(problem, reference, reference_metadata)
        hv_reference = reference_hypervolume_point(metric_reference)
        write_npz_atomic(suite / "references" / f"{name}-m{n_obj}.npz", objectives=reference, metric_objectives=metric_reference)
        write_json_atomic(suite / "references" / f"{name}-m{n_obj}.json", {**reference_metadata, "hypervolume_reference_point": hv_reference.tolist()})
        for method in methods:
            for seed in seeds:
                run_dir = output_root / namespace / name / f"m{n_obj}" / method / f"{_timestamp()}-seed{seed}"
                run_dir.mkdir(parents=True, exist_ok=False)
                child = {
                    "benchmark": name,
                    "implementation_status": str(resolved.get("implementation_status", "integration_smoke_not_reportable")),
                    "method": method,
                    "objectives": n_obj,
                    "decision_variables": n_var,
                    "population_size": population,
                    "evaluation_budget": budget,
                    "seed": seed,
                    "source_suite": resolved.get("tag"),
                    "formulation_source": problem.spec.formulation_source,
                }
                manifest = RunManifest.create(
                    child, root=provenance_root, source_paths=SOURCE_PATHS,
                )
                if manifest.source_sha256 != suite_manifest.source_sha256:
                    raise RuntimeError(
                        "source snapshot changed during the suite; refusing mixed provenance"
                    )
                write_yaml_atomic(run_dir / "config.resolved.yaml", child)
                write_text_atomic(run_dir / "config.sha256", config_digest(child) + "\n")
                write_json_atomic(run_dir / "manifest.json", manifest.as_dict())
                row = {**child, "run_dir": str(run_dir)}
                try:
                    started = time.perf_counter()
                    result = _method(resolved, method, problem, n_obj, population, budget, partitions, seed, run_dir, root)
                    elapsed = time.perf_counter() - started
                    metrics = _metrics(result, problem, elapsed, metric_reference, hv_reference,
                                       campaign_status, resolved.get("evaluation"),
                                       reference_metadata)
                    trace_payload = {
                        "weights": result.weights,
                        "decisions": result.decisions,
                        "objectives": result.objectives,
                    }
                    checkpoints = result.metadata.get("convergence_checkpoints", [])
                    if checkpoints:
                        trace_payload.update(
                            checkpoint_rounds=np.asarray([item["round"] for item in checkpoints]),
                            checkpoint_wall_time_seconds=np.asarray([
                                item["cumulative_wall_time_seconds"] for item in checkpoints
                            ]),
                            checkpoint_weights=np.asarray([item["weights"] for item in checkpoints]),
                            checkpoint_objectives=np.asarray([item["objectives"] for item in checkpoints]),
                        )
                    write_npz_atomic(run_dir / "trace.npz", **trace_payload)
                    write_json_atomic(run_dir / "metrics.json", metrics)
                    method_metadata = {
                        key: value for key, value in result.metadata.items()
                        if not key.startswith("_")
                    }
                    transport_state = result.metadata.get("_terminal_transport_state")
                    if transport_state is not None:
                        state_arrays = {
                            key: value for key, value in transport_state.items()
                            if key != "kind"
                        }
                        write_npz_atomic(
                            run_dir / "terminal_transport_state.npz", **state_arrays,
                        )
                        method_metadata["terminal_transport_state"] = {
                            "artifact": "terminal_transport_state.npz",
                            "kind": transport_state["kind"],
                            "fields": sorted(state_arrays),
                        }
                    write_json_atomic(
                        run_dir / "method_metadata.json", method_metadata)
                    row.update(status=campaign_status, work=result.work.as_dict())
                except (ExternalBaselineBlocked, UnsupportedSurfaceDimension) as error:
                    blocker = {"status": blocked_status, "error_type": type(error).__name__, "message": str(error)}
                    write_json_atomic(run_dir / "blocker.json", blocker)
                    row.update(blocker)
                except Exception as error:
                    failure = {"status": failed_status, "error_type": type(error).__name__, "message": str(error)}
                    write_json_atomic(run_dir / "failure.json", failure)
                    row.update(failure)
                rows.append(row)
                write_json_atomic(suite / "matrix_status.json", rows)
    counts = {status: sum(row["status"] == status for row in rows) for status in (campaign_status, blocked_status, failed_status)}
    if counts[failed_status]:
        suite_status = failed_status
    elif counts[blocked_status]:
        suite_status = f"{campaign_status}_with_explicit_blockers"
    else:
        suite_status = campaign_status
    summary = {"status": suite_status, "cells": len(rows), "counts": counts, "runs": rows}
    write_json_atomic(suite / "summary.json", summary)
    if counts[failed_status] and resolved.get("fail_on_algorithm_error", True):
        raise RuntimeError(f"{counts[failed_status]} campaign cells failed; see {suite}")
    return suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run_suite(
        load_and_resolve(args.config), root=args.root, source_root=args.source_root,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
