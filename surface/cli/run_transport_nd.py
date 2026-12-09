"""Controlled analytic-density transport diagnostics for M>=5."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from math import factorial
from pathlib import Path
import resource
import sys
import time
from typing import Any, Mapping

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions

from surface.runtime.artifacts import write_json_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest
from surface.transport.bernstein_moser_nd import (
    BernsteinMoserND,
    certify_nd,
    simplex_points,
)

SOURCE_PATHS = (
    "surface/cli/run_transport_nd.py",
    "surface/transport/bernstein_moser_nd.py",
)


class AnalyticDensityND:
    """Normalized DTLZ2 or radial-chart area density on a full simplex."""

    def __init__(
        self, *, objectives: int, kind: str, kappa: float, delta: float,
        samples: int, seed: int,
    ) -> None:
        if objectives < 5 or not 0.0 <= delta < 1.0 / objectives:
            raise ValueError("invalid high-dimensional analytic density")
        self.objectives = objectives
        self.kind, self.kappa, self.delta = kind, float(kappa), float(delta)
        raw = self.area_factor(simplex_points(samples, objectives, seed=seed))
        self.normalizer = float(np.mean(raw) / factorial(objectives - 1))
        check_points = simplex_points(samples, objectives, seed=seed + 1)
        self.normalization_disagreement = abs(
            float(np.mean(self(check_points)) / factorial(objectives - 1)) - 1.0
        )
        diagnostic = self.area_factor(simplex_points(samples, objectives, seed=seed + 2))
        self.measured_distortion = float(np.max(diagnostic) / np.min(diagnostic))

    def area_factor(self, coordinates: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(coordinates, dtype=float))
        barycentric = np.column_stack((1.0 - x.sum(axis=1), x))
        scale = 1.0 - self.objectives * self.delta
        weights = self.delta + scale * barycentric
        coordinate = scale * np.vstack((
            -np.ones((1, self.objectives - 1)),
            np.eye(self.objectives - 1),
        ))
        if self.kind == "dtlz2":
            norm = np.linalg.norm(weights, axis=1)
            image = weights / norm[:, None]
            derivative = (
                np.eye(self.objectives)[None]
                - image[:, :, None] * image[:, None, :]
            ) / norm[:, None, None]
        elif self.kind == "radial":
            center = np.full(self.objectives, 1.0 / self.objectives)
            displacement = weights - center
            radial = np.exp(self.kappa * np.sum(displacement**2, axis=1))
            derivative = radial[:, None, None] * (
                np.eye(self.objectives)[None]
                + weights[:, :, None]
                * (2.0 * self.kappa * displacement)[:, None, :]
            )
        else:
            raise ValueError(f"unknown analytic density kind: {self.kind}")
        jacobian = np.einsum("nom,mi->noi", derivative, coordinate)
        gram = np.einsum("noi,noj->nij", jacobian, jacobian)
        return np.sqrt(np.maximum(np.linalg.det(gram), 0.0))

    def __call__(self, coordinates: np.ndarray) -> np.ndarray:
        return self.area_factor(coordinates) / self.normalizer


def _reference_points(objectives: int, partitions: int) -> np.ndarray:
    barycentric = np.asarray(
        get_reference_directions("das-dennis", objectives, n_partitions=partitions),
        dtype=float,
    )
    return barycentric[:, 1:]


def run(
    config: Mapping[str, Any], *, root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    objectives = int(resolved["objectives"])
    if resolved.get("benchmark") != "transport_ablation_nd" or objectives < 5:
        raise ValueError("runner requires benchmark=transport_ablation_nd and objectives>=5")
    output_root = Path(resolved.get("output_root", "results"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    campaign = output_root / f"transport_ablation_m{objectives}" / "_campaigns" / f"{stamp}-{resolved['tag']}"
    campaign.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(campaign / "config.resolved.yaml", resolved)
    manifest = RunManifest.create(resolved, root=source_root, source_paths=SOURCE_PATHS)
    write_json_atomic(campaign / "manifest.json", manifest.as_dict())
    reference = _reference_points(objectives, int(resolved["partitions"]))
    rows = []
    for scenario in resolved["scenarios"]:
        density = AnalyticDensityND(
            objectives=objectives, kind=str(scenario["kind"]),
            kappa=float(scenario.get("kappa", 0.0)), delta=float(resolved["delta"]),
            samples=int(resolved["normalization_samples"]),
            seed=int(resolved["seed"]) + int(scenario["seed_offset"]),
        )
        for variant in resolved["variants"]:
            started = time.perf_counter()
            solver = BernsteinMoserND(
                objectives=objectives,
                degree=int(variant["degree"]),
                collocation_points=int(variant["collocation_points"]),
                flow_steps=int(variant["flow_steps"]),
                regularization=float(variant["regularization"]),
                linear_solver=str(variant.get("linear_solver", "regularized_normal")),
                device=str(resolved.get("device", "cuda")),
                batch_size=int(variant.get("batch_size", 8192)),
                collocation_scheme=str(variant.get("collocation_scheme", "sobol_interior")),
                face_fraction=float(variant.get("face_fraction", 0.35)),
                face_concentration=float(variant.get("face_concentration", 0.25)),
                enforce_permutation_equivariance=bool(variant.get("enforce_permutation_equivariance", False)),
                lsqr_atol=float(variant.get("lsqr_atol", 1.0e-12)),
                lsqr_btol=float(variant.get("lsqr_btol", 1.0e-12)),
                lsqr_iteration_limit=(None if variant.get("lsqr_iteration_limit") is None else int(variant["lsqr_iteration_limit"])),
            )
            fitted, fit = solver.fit(
                density, seed=int(resolved["seed"]) + int(scenario["seed_offset"]),
            )
            certificate = certify_nd(
                fitted, reference, density,
                samples=tuple(int(value) for value in resolved["certificate_samples"]),
                seed=int(resolved["seed"]) + 1000 + int(scenario["seed_offset"]),
            )
            rows.append({
                "objectives": objectives, "returned_count": len(reference),
                "scenario": scenario["id"], "role": scenario["role"],
                "variant": variant["id"], "degree": int(variant["degree"]),
                "external_reported_degree": variant.get("external_reported_degree"),
                "basis_order_convention": variant.get("basis_order_convention", "repository degree d uses barycentric polynomial degree d-2"),
                "field_degrees_of_freedom": int(len(fitted.coefficients)),
                "collocation_points": int(variant["collocation_points"]),
                "flow_steps": int(variant["flow_steps"]),
                "linear_solver": variant.get("linear_solver", "regularized_normal"),
                "density_normalization_disagreement": density.normalization_disagreement,
                "measured_density_distortion": density.measured_distortion,
                "wall_time_seconds": time.perf_counter() - started,
                "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                **fit, **certificate,
            })
            write_json_atomic(campaign / "results.partial.json", rows)
    thresholds = resolved["thresholds"]
    candidates = []
    for variant in resolved["variants"]:
        required = [
            row for row in rows
            if row["variant"] == variant["id"] and row["role"] == "selection"
        ]
        passed = bool(required) and all(
            row["density_normalization_disagreement"] <= thresholds["density_normalization_disagreement"]
            and row["minimum_orientation_ratio"] >= thresholds["minimum_orientation_ratio"]
            and row["maximum_face_drift"] <= thresholds["maximum_face_drift"]
            and row["maximum_cell_condition"] <= thresholds["maximum_cell_condition"]
            and row["heldout_divergence_error"] <= thresholds["heldout_divergence_error"]
            and row["independent_mass_residual_high"] <= thresholds["independent_mass_residual_high"]
            and row["mass_refinement_disagreement"] <= thresholds["mass_refinement_disagreement"]
            for row in required
        )
        candidates.append({
            "variant": variant["id"], "passed": passed,
            "worst_residual": max(row["independent_mass_residual_high"] for row in required),
            "worst_condition": max(row["maximum_cell_condition"] for row in required),
        })
    passing = [candidate for candidate in candidates if candidate["passed"]]
    selected = min(passing, key=lambda item: item["worst_residual"])["variant"] if passing else None
    decision = {
        "status": "selected_for_m6_diagnostic" if selected and objectives == 6 else ("diagnostic_variant_passed" if selected else "no_variant_passed"),
        "selected_variant": selected,
        "candidates": candidates,
        "limitations": [
            f"M={objectives} controlled analytic densities only",
            "independent certificate uses finite-difference pullback Jacobians at sampled interior points",
            "a passing diagnostic does not promote M>=5 to a theorem-backed or production benchmark",
            "no high-dimensional cell tessellation or curved-cell mass integral is claimed",
        ],
    }
    write_json_atomic(campaign / "results.json", rows)
    write_json_atomic(campaign / "decision.json", decision)
    return campaign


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
