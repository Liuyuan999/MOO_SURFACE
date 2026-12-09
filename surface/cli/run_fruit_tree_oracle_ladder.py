"""Run the Fruit Tree M=6 exact-J transport and returned-resolution ladder."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from math import factorial
from pathlib import Path
import json
import resource
import time
from typing import Any, Mapping

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.mogym_pf_area import (
    PFAreaReference,
    evaluate_pf_area_metrics,
    fruit_tree_soft_chart_area_factors,
    fruit_tree_soft_policies,
)
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.solvers.mdp_policy import evaluate_policy
from surface.transport.bernstein_moser_nd import BernsteinMoserND, certify_nd, simplex_points

Array = np.ndarray
SOURCE_PATHS = (
    "surface/benchmarks/mogym/tabular.py",
    "surface/cli/run_fruit_tree_oracle_ladder.py",
    "surface/evaluation/mogym_pf_area.py",
    "surface/transport/bernstein_moser_nd.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _load_reference(path: Path) -> tuple[PFAreaReference, Mapping[str, Any]]:
    artifact = path.resolve()
    if artifact.is_dir():
        artifact = artifact / "reference.npz"
    diagnostics = json.loads(artifact.with_name("diagnostics.json").read_text())
    with np.load(artifact) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    return PFAreaReference(
        weights=arrays["weights"],
        vector_returns=arrays["vector_returns"],
        area_factors=arrays["area_factors"],
        scramble_ids=arrays["scramble_ids"].astype(int),
        bellman_residuals=arrays["bellman_residuals"],
        policy_evaluation_residuals=arrays["policy_evaluation_residuals"],
        samples_per_scramble=int(diagnostics["samples_per_scramble"]),
        scrambles=int(diagnostics["scrambles"]),
        seed=int(diagnostics["seed"]),
    ), diagnostics


class FruitTreeExactDensity:
    """Normalized exact soft-policy PF-area density, evaluated without a cache."""

    def __init__(
        self, model, *, temperature: float, samples: int, seed: int,
        batch_size: int = 2048,
    ) -> None:
        self.model = model
        self.temperature = float(temperature)
        self.batch_size = int(batch_size)
        calibration = simplex_points(samples, model.objectives, seed=seed)
        raw = self.area(calibration)
        self.normalizer = float(np.mean(raw) / factorial(model.objectives - 1))
        check = simplex_points(samples, model.objectives, seed=seed + 1)
        self.normalization_disagreement = abs(
            float(np.mean(self(check)) / factorial(model.objectives - 1)) - 1.0
        )
        self.minimum_calibration_area = float(np.min(raw))
        self.maximum_calibration_area = float(np.max(raw))
        self.measured_distortion = self.maximum_calibration_area / self.minimum_calibration_area

    def area(self, coordinates: Array) -> Array:
        intrinsic = np.atleast_2d(np.asarray(coordinates, dtype=float))
        barycentric = np.column_stack((1.0 - intrinsic.sum(axis=1), intrinsic))
        if np.min(barycentric) < -1.0e-8:
            raise ValueError("Fruit Tree density evaluated outside the simplex")
        barycentric = np.maximum(barycentric, 0.0)
        barycentric /= barycentric.sum(axis=1, keepdims=True)
        blocks = []
        for start in range(0, len(barycentric), self.batch_size):
            blocks.append(fruit_tree_soft_chart_area_factors(
                self.model,
                barycentric[start:start + self.batch_size],
                temperature=self.temperature,
            )[2])
        return np.concatenate(blocks)

    def __call__(self, coordinates: Array) -> Array:
        return self.area(coordinates) / self.normalizer


def _weights(partitions: int, objectives: int) -> Array:
    return np.asarray(
        get_reference_directions("das-dennis", objectives, n_partitions=partitions),
        dtype=float,
    )


def _policy_disagreement(model, policies: Array, returns: Array) -> float:
    return max(
        float(np.max(np.abs(evaluate_policy(model, policy).initial_return - returns[index])))
        for index, policy in enumerate(policies)
    )


def _transport_only_admission(
    resolved: Mapping[str, Any], run_dir: Path, fitted, fit: Mapping[str, Any],
    density: FruitTreeExactDensity, *, fit_seconds: float,
) -> Path:
    """Certify several flow resolutions without policy/HV evaluation."""
    thresholds = resolved["thresholds"]
    rows = []
    for flow_steps in resolved.get("flow_steps_variants", [fitted.flow_steps]):
        map_ = replace(fitted, flow_steps=int(flow_steps))
        write_npz_atomic(
            run_dir / f"transport_map-flow{flow_steps}.npz",
            coefficients=np.asarray(map_.coefficients),
            degree=np.asarray(map_.degree),
            flow_steps=np.asarray(map_.flow_steps),
            density_normalizer=np.asarray(density.normalizer),
        )
        certificate_pass = bool(density.normalization_disagreement <= thresholds["density_normalization_disagreement"])
        for partitions in resolved.get("certificate_partitions", resolved["partitions"]):
            started = time.perf_counter()
            try:
                points = _weights(int(partitions), map_.objectives)[:, 1:]
                certificate = certify_nd(
                    map_, points, density,
                    samples=tuple(int(value) for value in resolved["certificate_samples"]),
                    seed=int(resolved["seed"]) + 1000 + int(partitions) + int(flow_steps),
                )
                passed = bool(
                    fit["heldout_divergence_error"] <= thresholds["heldout_divergence_error"]
                    and certificate["independent_mass_residual_high"] <= thresholds["independent_mass_residual_high"]
                    and certificate["minimum_orientation_ratio"] >= thresholds["minimum_orientation_ratio"]
                    and certificate["maximum_face_drift"] <= thresholds["maximum_face_drift"]
                    and certificate["maximum_cell_condition"] <= thresholds["maximum_cell_condition"]
                )
                row = {
                    "kind": "independent_transport_certificate",
                    "flow_steps": int(flow_steps),
                    "partitions": int(partitions),
                    "returned_count": int(len(points)),
                    "passed": passed,
                    "wall_time_seconds": time.perf_counter() - started,
                    **certificate,
                }
            except Exception as error:
                passed = False
                row = {
                    "kind": "independent_transport_certificate",
                    "flow_steps": int(flow_steps),
                    "partitions": int(partitions),
                    "passed": False,
                    "wall_time_seconds": time.perf_counter() - started,
                    "failure_type": type(error).__name__,
                    "failure": str(error),
                }
            certificate_pass = certificate_pass and passed
            rows.append(row)
            write_json_atomic(run_dir / "results.partial.json", rows)
        probe_pass = True
        for partitions in resolved.get("domain_probe_partitions", []):
            started = time.perf_counter()
            try:
                points = _weights(int(partitions), map_.objectives)[:, 1:]
                mapped = map_.apply(points)
                barycentric = np.column_stack((1.0 - mapped.sum(axis=1), mapped))
                row = {
                    "kind": "simplex_domain_probe",
                    "flow_steps": int(flow_steps),
                    "partitions": int(partitions),
                    "returned_count": int(len(points)),
                    "passed": bool(np.min(barycentric) >= -1.0e-10),
                    "minimum_barycentric": float(np.min(barycentric)),
                    "wall_time_seconds": time.perf_counter() - started,
                }
            except Exception as error:
                row = {
                    "kind": "simplex_domain_probe",
                    "flow_steps": int(flow_steps),
                    "partitions": int(partitions),
                    "passed": False,
                    "wall_time_seconds": time.perf_counter() - started,
                    "failure_type": type(error).__name__,
                    "failure": str(error),
                }
            probe_pass = probe_pass and bool(row["passed"])
            rows.append(row)
            write_json_atomic(run_dir / "results.partial.json", rows)
        for row in rows:
            if row["flow_steps"] == int(flow_steps):
                row["flow_variant_admitted"] = bool(certificate_pass and probe_pass)
    admitted = sorted({row["flow_steps"] for row in rows if row.get("flow_variant_admitted")})
    write_json_atomic(run_dir / "results.json", rows)
    write_json_atomic(run_dir / "summary.json", {
        "status": "fruit_tree_exact_j_transport_admitted" if admitted else "fruit_tree_exact_j_transport_blocked",
        "admitted_flow_steps": admitted,
        "smallest_admitted_flow_steps": admitted[0] if admitted else None,
        "fit_wall_time_seconds": fit_seconds,
        "transport_fit": dict(fit),
        "thresholds": thresholds,
        "not_a_baseline": True,
        "density": {
            "normalizer": density.normalizer,
            "normalization_disagreement": density.normalization_disagreement,
            "minimum_calibration_area": density.minimum_calibration_area,
            "maximum_calibration_area": density.maximum_calibration_area,
            "measured_distortion": density.measured_distortion,
        },
    })
    return run_dir


def run(
    config: Mapping[str, Any], *, root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "fruit_tree_oracle_transport_ladder":
        raise ValueError("wrong benchmark for Fruit Tree oracle ladder")
    model = make_tabular_momdp("fruit_tree", discount=float(resolved["gamma"]))
    if model.objectives != 6:
        raise RuntimeError("Fruit Tree objective dimension changed")
    reference_path = Path(resolved["reference_artifact"])
    if not reference_path.is_absolute():
        reference_path = root / reference_path
    reference, reference_diagnostics = _load_reference(reference_path)
    output_root = Path(resolved.get("output_root", "results/mogym_v35/oracle_transport"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    run_dir = output_root / "fruit_tree" / "m6" / f"{_timestamp()}-{resolved['tag']}"
    run_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(run_dir / "config.resolved.yaml", resolved)
    write_json_atomic(run_dir / "manifest.json", RunManifest.create(
        resolved, root=source_root, source_paths=SOURCE_PATHS,
    ).as_dict())

    density_started = time.perf_counter()
    density = FruitTreeExactDensity(
        model,
        temperature=float(resolved["beta"]),
        samples=int(resolved["normalization_samples"]),
        seed=int(resolved["seed"]),
        batch_size=int(resolved.get("density_batch_size", 2048)),
    )
    density_seconds = time.perf_counter() - density_started
    variant = resolved["transport"]
    solver = BernsteinMoserND(
        objectives=6,
        degree=int(variant["degree"]),
        collocation_points=int(variant["collocation_points"]),
        flow_steps=int(variant["flow_steps"]),
        regularization=float(variant["regularization"]),
        linear_solver=str(variant["linear_solver"]),
        device=str(variant.get("device", "cuda")),
        batch_size=int(variant.get("batch_size", 8192)),
        collocation_scheme=str(variant["collocation_scheme"]),
        face_fraction=float(variant.get("face_fraction", 0.35)),
        face_concentration=float(variant.get("face_concentration", 0.25)),
        enforce_permutation_equivariance=False,
        lsqr_atol=float(variant.get("lsqr_atol", 1.0e-10)),
        lsqr_btol=float(variant.get("lsqr_btol", 1.0e-10)),
        lsqr_iteration_limit=int(variant.get("lsqr_iteration_limit", 500)),
    )
    fit_started = time.perf_counter()
    fitted, fit = solver.fit(density, seed=int(resolved["seed"]) + 101)
    fit_seconds = time.perf_counter() - fit_started
    write_npz_atomic(
        run_dir / "transport_map.npz",
        coefficients=np.asarray(fitted.coefficients),
        degree=np.asarray(fitted.degree),
        flow_steps=np.asarray(fitted.flow_steps),
        density_normalizer=np.asarray(density.normalizer),
    )

    rows = []
    if bool(resolved.get("transport_only_admission", False)):
        return _transport_only_admission(
            resolved, run_dir, fitted, fit, density, fit_seconds=fit_seconds,
        )

    thresholds = resolved["thresholds"]
    for partitions in resolved["partitions"]:
        base_weights = _weights(int(partitions), model.objectives)
        base_intrinsic = base_weights[:, 1:]
        certificate = certify_nd(
            fitted, base_intrinsic, density,
            samples=tuple(int(value) for value in resolved["certificate_samples"]),
            seed=int(resolved["seed"]) + 1000 + int(partitions),
        )
        transported_intrinsic = fitted.apply(base_intrinsic)
        transported_weights = np.column_stack((
            1.0 - transported_intrinsic.sum(axis=1), transported_intrinsic,
        ))
        minimum_barycentric = float(np.min(transported_weights))
        if minimum_barycentric < -1.0e-8:
            raise RuntimeError("Fruit Tree oracle transport left the simplex")
        numerical_correction = float(np.max(np.maximum(-transported_weights, 0.0)))
        transported_weights = np.maximum(transported_weights, 0.0)
        transported_weights /= transported_weights.sum(axis=1, keepdims=True)
        for method, weights in (("uniform", base_weights), ("oracle_j", transported_weights)):
            returns = fruit_tree_soft_chart_area_factors(
                model, weights, temperature=float(resolved["beta"]),
            )[0]
            policies = fruit_tree_soft_policies(
                model, weights, temperature=float(resolved["beta"]),
            )
            metrics, masses = evaluate_pf_area_metrics(returns, reference, model=model)
            policy_disagreement = _policy_disagreement(model, policies, returns)
            artifact = f"p{partitions}-{method}.npz"
            write_npz_atomic(
                run_dir / artifact,
                weights=weights,
                policies=policies,
                vector_returns=returns,
                voronoi_masses=masses,
            )
            row = {
                "method": method,
                "role": "analytic_exact_j_diagnostic" if method == "oracle_j" else "uniform_control",
                "partitions": int(partitions),
                "returned_count": int(len(weights)),
                "artifact": artifact,
                "maximum_policy_return_disagreement": policy_disagreement,
                "minimum_transported_barycentric": minimum_barycentric,
                "maximum_numerical_simplex_correction": numerical_correction,
                **metrics,
            }
            if method == "oracle_j":
                row.update(certificate)
                row["transport_passed_diagnostic_gates"] = bool(
                    fit["heldout_divergence_error"] <= thresholds["heldout_divergence_error"]
                    and certificate["independent_mass_residual_high"] <= thresholds["independent_mass_residual_high"]
                    and certificate["minimum_orientation_ratio"] >= thresholds["minimum_orientation_ratio"]
                    and certificate["maximum_face_drift"] <= thresholds["maximum_face_drift"]
                    and certificate["maximum_cell_condition"] <= thresholds["maximum_cell_condition"]
                )
            rows.append(row)
            write_json_atomic(run_dir / "results.partial.json", rows)

    diagnostic_pass = all(
        row["transport_passed_diagnostic_gates"]
        for row in rows if row["method"] == "oracle_j"
    )
    summary = {
        "status": "fruit_tree_oracle_transport_diagnostic_passed" if diagnostic_pass else "fruit_tree_oracle_transport_diagnostic_blocked",
        "not_a_baseline": True,
        "reference_artifact": str(reference_path),
        "reference_admitted": bool(
            reference_diagnostics["maximum_bellman_residual"] <= float(resolved["tolerance"])
        ),
        "density": {
            "normalizer": density.normalizer,
            "normalization_disagreement": density.normalization_disagreement,
            "minimum_calibration_area": density.minimum_calibration_area,
            "maximum_calibration_area": density.maximum_calibration_area,
            "measured_distortion": density.measured_distortion,
            "wall_time_seconds": density_seconds,
            "representation": "direct batched exact soft-tree Jacobian; no density cache",
        },
        "transport": {
            "repository_degree": int(variant["degree"]),
            "external_reported_degree": variant.get("external_reported_degree"),
            "basis_order_convention": variant["basis_order_convention"],
            "field_degrees_of_freedom": int(len(fitted.coefficients)),
            "wall_time_seconds": fit_seconds,
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            **fit,
        },
        "limitations": [
            "analytic exact-J is a Fruit Tree diagnostic, not a general baseline",
            "the current M6 certificate is an independent pointwise pullback test, not a five-dimensional curved-cell integral",
            "returned-set PF-area residual is separately measured by the frozen independent exact-J reference",
        ],
    }
    write_json_atomic(run_dir / "results.json", rows)
    write_json_atomic(run_dir / "summary.json", summary)
    if not reference_diagnostics or density.normalization_disagreement > thresholds["density_normalization_disagreement"]:
        raise RuntimeError("Fruit Tree exact-J density failed normalization")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run(
        load_and_resolve(args.config), root=args.root, source_root=args.source_root,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
