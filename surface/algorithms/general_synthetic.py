"""Shared-solver Uniform and SURFACE integration paths for ZDT/DTLZ smoke runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions

from surface.api.method import MethodResult
from surface.api.solver import ScalarizedSolver, SolverRequest
from surface.geometry.reconstruction import LocalWendlandP2, area_factor
from surface.geometry.reconstruction_nd import (
    LocalWendlandP2ND, RadialS4WendlandP2M4, area_factor_nd,
)
from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.transport.bernstein_moser_m4 import BernsteinMoserM4, MoserMapM4, certify_m4
from surface.transport.bernstein_moser_nd import BernsteinMoserND, certify_nd, simplex_points
from surface.transport.density_nd import (
    ContinuousReconstructionDensityND, DampedSampledDensityND, SampledShepardDensityND,
)
from surface.transport.density_m4 import (
    ContinuousReconstructionDensityM4,
    DampedCacheDensityM4,
    PiecewiseLinearDensityM4,
)

from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates
from surface.runtime.work import WorkCounters
from surface.runtime.checkpoint import load_round_checkpoint, save_round_checkpoint
from surface.runtime.progress import ProgressReporter
from surface.transport.bernstein_moser import BernsteinMoser
from surface.transport.density import (
    ContinuousReconstructionDensityM3, DampedCacheDensityM3, PiecewiseLinearDensityM3,
)
from surface.transport.inverse_cdf import inverse_cdf

Array = np.ndarray


class UnsupportedSurfaceDimension(RuntimeError):
    """Raised instead of silently substituting a non-manuscript M>=4 transport."""


@dataclass(frozen=True)
class GeneralSurfaceSettings:
    objectives: int
    partitions: int
    rounds: int
    alpha: float
    delta: float
    cache_level: int = 4
    density_representation: str = "piecewise_linear_cache"
    density_normalization_samples: int = 8192
    reconstruction_stencil: int = 18
    reconstruction_kind: str = "vector_wendland_p2"
    transport_backend: str = "numpy"
    transport_device: str = "cuda"
    transport_batch_size: int = 65536
    reconstruction_support_multiple: float = 3.0
    transport_degree: int = 3
    transport_collocation_points: int = 256
    transport_flow_steps: int = 12
    transport_regularization: float = 1e-10
    transport_linear_solver: str = "regularized_normal"
    transport_collocation_scheme: str = "sobol_interior"
    transport_enforce_s4: bool = False
    transport_enforce_permutation_equivariance: bool = False
    transport_face_fraction: float = 0.35
    transport_face_concentration: float = 0.25
    transport_lsqr_iteration_limit: int | None = None
    transport_lsqr_atol: float = 1.0e-12
    transport_lsqr_btol: float = 1.0e-12
    transport_certificate_subdivisions: int = 2
    transport_certificate_samples_low: int = 16
    transport_certificate_samples_high: int = 32
    inverse_cdf_grid_size: int = 1025
    density_cache_points: int = 2048
    matched_inner_steps_per_returned_point: int | None = None

    def __post_init__(self) -> None:
        if self.transport_backend not in {"numpy", "torch"}:
            raise ValueError("transport_backend must be numpy or torch")
        if self.transport_linear_solver not in {"regularized_normal", "column_scaled_ridge", "column_scaled_lsqr"}:
            raise ValueError("unsupported transport linear solver")
        if self.density_representation not in {"piecewise_linear_cache", "continuous_reconstruction"}:
            raise ValueError("unsupported density representation")
        if self.reconstruction_kind not in {"vector_wendland_p2", "radial_s4"}:
            raise ValueError("unsupported reconstruction kind")
        if self.reconstruction_kind == "radial_s4" and self.objectives != 4:
            raise ValueError("radial_s4 reconstruction is currently restricted to M=4")
        if self.transport_collocation_scheme not in {
            "sobol_interior", "face_enriched_s4",
            "face_enriched_permutation_balanced",
            "near_face_no_rejection_permutation_balanced",
        }:
            raise ValueError("unsupported transport collocation scheme")
        if self.density_normalization_samples < 2:
            raise ValueError("density normalization sample count must be at least two")
        if self.objectives < 2 or self.partitions < 1 or self.rounds < 0:
            raise ValueError("invalid objective, partition, or round count")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must lie in (0,1]")
        if (
            self.transport_certificate_samples_low < 1
            or self.transport_certificate_samples_high < self.transport_certificate_samples_low
        ):
            raise ValueError("invalid transport certificate sample counts")
        if self.density_cache_points < 1:
            raise ValueError("density_cache_points must be positive")
        if (
            self.matched_inner_steps_per_returned_point is not None
            and self.matched_inner_steps_per_returned_point < self.rounds + 1
        ):
            raise ValueError(
                "matched_inner_steps_per_returned_point must permit at least one "
                "step in every free-slot solve"
            )
        if not 0.0 <= self.delta < 1.0 / self.objectives:
            raise ValueError("delta must define the full or a nonempty trimmed simplex")


def _inner_step_schedule(
    settings: GeneralSurfaceSettings,
) -> tuple[int | None, tuple[int | None, ...], int | None]:
    """Allocate the same cumulative inner budget to every returned slot."""
    budget = settings.matched_inner_steps_per_returned_point
    if budget is None:
        return None, (None,) * settings.rounds, None
    quotient, remainder = divmod(budget, settings.rounds + 1)
    schedule = tuple(
        quotient + (1 if index < remainder else 0)
        for index in range(settings.rounds + 1)
    )
    return budget, schedule[:-1], schedule[-1]


def _inner_budget_metadata(settings: GeneralSurfaceSettings) -> dict[str, object]:
    corner, rounds, terminal = _inner_step_schedule(settings)
    return {
        "mode": (
            "solver_default_unmatched"
            if settings.matched_inner_steps_per_returned_point is None
            else "exact_cumulative_per_returned_point"
        ),
        "per_returned_point": settings.matched_inner_steps_per_returned_point,
        "corner_steps": corner,
        "free_round_steps": list(rounds),
        "free_terminal_steps": terminal,
    }


def initial_weights(objectives: int, partitions: int, delta: float) -> Array:
    base = np.asarray(
        get_reference_directions("das-dennis", objectives, n_partitions=partitions),
        dtype=float,
    )
    return delta + (1.0 - objectives * delta) * base


def run_uniform_shared(solver: ScalarizedSolver, settings: GeneralSurfaceSettings) -> MethodResult:
    weights = initial_weights(settings.objectives, settings.partitions, settings.delta)
    result = solver.solve(SolverRequest(
        weights=weights,
        inner_steps=settings.matched_inner_steps_per_returned_point,
        terminal=True,
    ))
    return MethodResult(
        weights=weights,
        decisions=result.decisions,
        objectives=result.objectives,
        work=result.work,
        metadata={
            "algorithm": "uniform",
            "weight_policy": "fixed Das-Dennis grid; no adaptation",
            "terminal_protocol": "one shared-solver terminal pass",
            "inner_solver_budget": _inner_budget_metadata(settings),
            "solver_diagnostics": [result.diagnostics],
            "reporting_status": "smoke_only_not_reportable",
        },
    )


def run_riesz_weights_shared(
    solver: ScalarizedSolver, settings: GeneralSurfaceSettings, *, seed: int,
) -> MethodResult:
    """Static Riesz s-energy reference directions with matched cardinality."""
    count = len(initial_weights(settings.objectives, settings.partitions, 0.0))
    base = np.asarray(
        get_reference_directions(
            "energy", settings.objectives, n_points=count, seed=seed,
        ),
        dtype=float,
    )
    weights = settings.delta + (1.0 - settings.objectives * settings.delta) * base
    result = solver.solve(SolverRequest(weights=weights, terminal=True))
    return MethodResult(
        weights=weights,
        decisions=result.decisions,
        objectives=result.objectives,
        work=result.work,
        metadata={
            "algorithm": "riesz_weights",
            "weight_policy": "static pymoo Riesz s-energy simplex directions",
            "source": "pymoo energy reference-direction implementation; s=M^2",
            "terminal_protocol": "one shared-solver terminal pass",
            "solver_diagnostics": [result.diagnostics],
            "reporting_status": "candidate_control_not_pf_repulsion_baseline",
        },
    )

def _m2_surface(solver: ScalarizedSolver, settings: GeneralSurfaceSettings) -> MethodResult:
    started = time.perf_counter()
    count = settings.partitions + 1
    left, right = settings.delta, 1.0 - settings.delta
    coordinate = np.linspace(left, right, count)
    grid = np.linspace(left, right, settings.inverse_cdf_grid_size)
    density = np.ones_like(grid) / (right - left)
    corners = np.array([0, count - 1])
    free = np.arange(1, count - 1)
    weights = np.column_stack((coordinate, 1.0 - coordinate))
    corner_steps, round_steps, terminal_steps = _inner_step_schedule(settings)
    corner_result = solver.solve(SolverRequest(
        weights=weights[corners], inner_steps=corner_steps,
    ))
    total_work = corner_result.work
    warm: Array | None = None
    round_diagnostics = []
    convergence_checkpoints = []
    update_diagnostics = []
    for round_index in range(settings.rounds):
        current = solver.solve(SolverRequest(
            weights=weights[free], warm_starts=warm,
            inner_steps=round_steps[round_index],
        ))
        total_work += current.work
        values = np.empty((count, settings.objectives), dtype=float)
        values[corners] = corner_result.objectives
        values[free] = current.objectives
        convergence_checkpoints.append({
            "round": round_index,
            "phase": "pre_update",
            "cumulative_wall_time_seconds": time.perf_counter() - started,
            "weights": weights.tolist(),
            "objectives": values.tolist(),
        })
        old_density = density.copy()
        old_coordinate = coordinate.copy()
        slopes = np.linalg.norm(np.diff(values, axis=0), axis=1) / np.diff(coordinate)
        mids = 0.5 * (coordinate[1:] + coordinate[:-1])
        reconstructed = np.interp(grid, mids, slopes, left=slopes[0], right=slopes[-1])
        reconstructed = np.maximum(reconstructed, 1e-15)
        reconstructed /= np.trapezoid(reconstructed, grid)
        density = (1.0 - settings.alpha) * density + settings.alpha * reconstructed
        coordinate = inverse_cdf(grid, density, np.linspace(0.0, 1.0, count))
        coordinate[0], coordinate[-1] = left, right
        weights = np.column_stack((coordinate, 1.0 - coordinate))
        update_diagnostics.append({
            "round": round_index + 1,
            "density_change_sup": float(np.max(np.abs(density - old_density))),
            "weight_displacement_max": float(np.max(np.abs(coordinate - old_coordinate))),
        })
        warm = current.decisions
        round_diagnostics.append(current.diagnostics)
    terminal = solver.solve(
        SolverRequest(
            weights=weights[free], warm_starts=warm,
            inner_steps=terminal_steps, terminal=True,
        )
    )
    total_work += terminal.work
    decisions = np.empty((count, terminal.decisions.shape[1]))
    objectives = np.empty((count, settings.objectives))
    decisions[corners], objectives[corners] = corner_result.decisions, corner_result.objectives
    decisions[free], objectives[free] = terminal.decisions, terminal.objectives
    convergence_checkpoints.append({
        "round": settings.rounds,
        "phase": "terminal",
        "cumulative_wall_time_seconds": time.perf_counter() - started,
        "weights": weights.tolist(),
        "objectives": objectives.tolist(),
    })
    return MethodResult(
        weights=weights,
        decisions=decisions,
        objectives=objectives,
        work=total_work,
        metadata={
            "algorithm": "surface",
            "dimension_path": "M=2 piecewise-linear chord density + inverse CDF",
            "round_solver_diagnostics": round_diagnostics,
            "terminal_solver_diagnostics": terminal.diagnostics,
            "convergence_checkpoints": convergence_checkpoints,
            "update_diagnostics": update_diagnostics,
            "_terminal_transport_state": {
                "kind": "m2_inverse_cdf",
                "grid": grid.copy(),
                "density": density.copy(),
                "coordinate": coordinate.copy(),
            },
            "inner_solver_budget": _inner_budget_metadata(settings),
            "reporting_status": "smoke_only_not_reportable",
        },
    )


def _m3_surface(solver: ScalarizedSolver, settings: GeneralSurfaceSettings) -> MethodResult:
    started = time.perf_counter()
    mesh = triangular_lattice(settings.partitions)
    reference = mesh.uv
    weights = trimmed_barycentric_coordinates(reference, settings.delta)
    corners, free = mesh.corner_indices, mesh.free_indices
    corner_steps, round_steps, terminal_steps = _inner_step_schedule(settings)
    corner_result = solver.solve(SolverRequest(
        weights=weights[corners], inner_steps=corner_steps,
    ))
    total_work = corner_result.work
    warm: Array | None = None
    caches: list[PiecewiseLinearDensityM3] = []
    transport_class = BernsteinMoser
    if settings.transport_backend == "torch":
        from surface.transport.torch_moser import TorchBernsteinMoser
        transport_class = TorchBernsteinMoser
    transport_arguments = dict(
        degree=settings.transport_degree,
        collocation_points=settings.transport_collocation_points,
        flow_steps=settings.transport_flow_steps,
        regularization=settings.transport_regularization,
        certificate_subdivisions=settings.transport_certificate_subdivisions,
    )
    if settings.transport_backend == "torch":
        transport_arguments.update(
            device=settings.transport_device, batch_size=settings.transport_batch_size,
        )
    transport = transport_class(**transport_arguments)
    cache_mesh = triangular_lattice(settings.cache_level)
    continuous_density = ContinuousReconstructionDensityM3.empty(
        alpha=settings.alpha,
        finite_difference_step=0.25 / max(settings.partitions, 1),
    )
    density = (
        continuous_density
        if settings.density_representation == "continuous_reconstruction"
        else DampedCacheDensityM3(tuple(caches), settings.alpha)
    )
    reconstruction_nodes_history: list[Array] = []
    reconstruction_values_history: list[Array] = []
    certificates, round_diagnostics = [], []
    convergence_checkpoints, update_diagnostics = [], []
    terminal_map = None
    for round_index in range(settings.rounds):
        current = solver.solve(SolverRequest(
            weights=weights[free], warm_starts=warm,
            inner_steps=round_steps[round_index],
        ))
        total_work += current.work
        values = np.empty((len(weights), settings.objectives))
        values[corners], values[free] = corner_result.objectives, current.objectives
        convergence_checkpoints.append({
            "round": round_index,
            "phase": "pre_update",
            "cumulative_wall_time_seconds": time.perf_counter() - started,
            "weights": weights.tolist(),
            "objectives": values.tolist(),
        })
        old_density = density(cache_mesh.uv)
        old_reference = reference.copy()
        reconstruction = LocalWendlandP2(
            reference,
            values,
            settings.reconstruction_stencil,
            settings.reconstruction_support_multiple,
        )
        reconstruction_nodes_history.append(reference.copy())
        reconstruction_values_history.append(values.copy())
        if settings.density_representation == "continuous_reconstruction":
            continuous_density = continuous_density.append(
                reconstruction,
                samples=settings.density_normalization_samples,
                seed=32001 + 2 * round_index,
            )
            density = continuous_density
        else:
            raw = np.maximum(
                area_factor(reconstruction, cache_mesh.uv, 0.25 / settings.cache_level),
                1e-15,
            )
            caches.append(PiecewiseLinearDensityM3.from_area_samples(settings.cache_level, raw))
            density = DampedCacheDensityM3(tuple(caches), settings.alpha)
        reference, certificate, terminal_map = transport.transport_with_map(mesh, density)
        reference[corners] = mesh.uv[corners]
        weights = trimmed_barycentric_coordinates(reference, settings.delta)
        update_diagnostics.append({
            "round": round_index + 1,
            "density_change_sup": float(np.max(np.abs(density(cache_mesh.uv) - old_density))),
            "weight_displacement_max": float(np.max(np.linalg.norm(reference - old_reference, axis=1))),
        })
        certificate_dict = asdict(certificate)
        if settings.density_representation == "continuous_reconstruction":
            certificate_dict["source_density_normalization_error"] = density.normalization_error(
                samples=settings.density_normalization_samples, seed=33001 + round_index,
            )
            certificate_dict["component_normalization_disagreement"] = float(
                density.normalization_disagreements[-1]
            )
        certificates.append(certificate_dict)
        round_diagnostics.append(current.diagnostics)
        warm = current.decisions
    terminal = solver.solve(
        SolverRequest(
            weights=weights[free], warm_starts=warm,
            inner_steps=terminal_steps, terminal=True,
        )
    )
    total_work += terminal.work
    decisions = np.empty((len(weights), terminal.decisions.shape[1]))
    objectives = np.empty((len(weights), settings.objectives))
    decisions[corners], objectives[corners] = corner_result.decisions, corner_result.objectives
    decisions[free], objectives[free] = terminal.decisions, terminal.objectives
    convergence_checkpoints.append({
        "round": settings.rounds,
        "phase": "terminal",
        "cumulative_wall_time_seconds": time.perf_counter() - started,
        "weights": weights.tolist(),
        "objectives": objectives.tolist(),
    })
    if terminal_map is None:
        terminal_state = None
    elif settings.density_representation == "continuous_reconstruction":
        terminal_state = {
            "kind": "m3_bernstein_moser_continuous_density",
            "degree": np.asarray(terminal_map.degree),
            "coefficients": np.asarray(terminal_map.coefficients),
            "uniform_density": np.asarray(terminal_map.uniform_density),
            "flow_steps": np.asarray(terminal_map.flow_steps),
            "reconstruction_nodes": np.stack(reconstruction_nodes_history),
            "reconstruction_values": np.stack(reconstruction_values_history),
            "density_normalizers": np.asarray(continuous_density.normalizers),
            "density_normalization_disagreements": np.asarray(
                continuous_density.normalization_disagreements
            ),
            "density_finite_difference_step": np.asarray(
                continuous_density.finite_difference_step
            ),
            "alpha": np.asarray(settings.alpha),
        }
    else:
        terminal_state = {
            "kind": "m3_bernstein_moser",
            "degree": np.asarray(terminal_map.degree),
            "coefficients": np.asarray(terminal_map.coefficients),
            "uniform_density": np.asarray(terminal_map.uniform_density),
            "flow_steps": np.asarray(terminal_map.flow_steps),
            "cache_level": np.asarray(settings.cache_level),
            "cache_values": np.stack([cache.values for cache in caches]),
            "cache_integrals": np.asarray([
                cache.unnormalized_integral for cache in caches
            ]),
            "alpha": np.asarray(settings.alpha),
        }
    return MethodResult(
        weights=weights,
        decisions=decisions,
        objectives=objectives,
        work=total_work,
        metadata={
            "algorithm": "surface",
            "dimension_path": (
                "M=3 Wendland P2 + direct continuous damped density + Bernstein-Moser"
                if settings.density_representation == "continuous_reconstruction"
                else "M=3 Wendland P2 + damped P1 cache + Bernstein-Moser"
            ),
            "transport_certificates": certificates,
            "round_solver_diagnostics": round_diagnostics,
            "terminal_solver_diagnostics": terminal.diagnostics,
            "convergence_checkpoints": convergence_checkpoints,
            "update_diagnostics": update_diagnostics,
            "inner_solver_budget": _inner_budget_metadata(settings),
            "_terminal_transport_map": terminal_map,
            "_terminal_transport_state": terminal_state,
            "reporting_status": "smoke_only_not_reportable",
        },
    )


def _m4_surface(
    solver: ScalarizedSolver, settings: GeneralSurfaceSettings, *,
    checkpoint_dir: Path | None = None, resume: bool = True,
    heartbeat_seconds: float = 60.0,
) -> MethodResult:
    if settings.transport_backend != "torch":
        raise UnsupportedSurfaceDimension("SURFACE M=4 requires the selected Torch transport backend")
    started = time.perf_counter()
    reporter = ProgressReporter(interval_seconds=heartbeat_seconds)
    reporter.emit(
        "experiment_start", objectives=4, partitions=settings.partitions,
        rounds=settings.rounds, checkpoint_dir=(
            None if checkpoint_dir is None else str(checkpoint_dir)
        ),
    )
    mesh = tetrahedral_lattice(settings.partitions)
    reference = mesh.uvw.copy()
    weights = settings.delta + (1.0 - 4.0 * settings.delta) * mesh.barycentric
    corners, free = mesh.corner_indices, mesh.free_indices
    corner_steps, round_steps, terminal_steps = _inner_step_schedule(settings)
    corner_result = solver.solve(SolverRequest(
        weights=weights[corners], inner_steps=corner_steps,
    ))
    total_work = corner_result.work
    warm: Array | None = None
    caches: list[PiecewiseLinearDensityM4] = []
    cache_mesh = tetrahedral_lattice(settings.cache_level)
    continuous_density = ContinuousReconstructionDensityM4.empty(
        alpha=settings.alpha,
        finite_difference_step=0.25 / max(settings.partitions, 1),
    )
    if settings.density_representation == "continuous_reconstruction":
        density = continuous_density
        diagnostic_points = simplex_points(4096, 4, seed=40501)
    else:
        density = DampedCacheDensityM4(tuple(caches), settings.alpha)
        diagnostic_points = cache_mesh.uvw
    reconstruction_nodes_history: list[Array] = []
    reconstruction_values_history: list[Array] = []
    transport = BernsteinMoserM4(
        degree=settings.transport_degree,
        collocation_points=settings.transport_collocation_points,
        flow_steps=settings.transport_flow_steps,
        regularization=settings.transport_regularization,
        linear_solver=settings.transport_linear_solver,
        device=settings.transport_device,
        collocation_scheme=settings.transport_collocation_scheme,
        enforce_s4=settings.transport_enforce_s4,
        lsqr_atol=settings.transport_lsqr_atol,
        lsqr_btol=settings.transport_lsqr_btol,
        batch_size=settings.transport_batch_size,
    )
    certificates, round_diagnostics = [], []
    convergence_checkpoints, update_diagnostics = [], []
    terminal_map = None
    previous_coefficients: Array | None = None
    start_round = 0
    if checkpoint_dir is not None and resume:
        restored = load_round_checkpoint(checkpoint_dir, settings=settings)
        if restored is not None:
            arrays, metadata = restored
            if settings.density_representation != "continuous_reconstruction":
                raise RuntimeError("M=4 restart currently requires continuous density")
            reference = arrays["reference"]
            weights = arrays["weights"]
            warm = arrays["warm"]
            reconstruction_nodes_history = list(arrays["reconstruction_nodes"])
            reconstruction_values_history = list(arrays["reconstruction_values"])
            reconstruction_class = (
                RadialS4WendlandP2M4
                if settings.reconstruction_kind == "radial_s4"
                else LocalWendlandP2ND
            )
            reconstruction_arguments = (
                (settings.delta,) if settings.reconstruction_kind == "radial_s4" else ()
            )
            rebuilt = tuple(
                reconstruction_class(
                    nodes, values, *reconstruction_arguments,
                    settings.reconstruction_stencil,
                    settings.reconstruction_support_multiple,
                )
                for nodes, values in zip(
                    reconstruction_nodes_history, reconstruction_values_history,
                )
            )
            continuous_density = ContinuousReconstructionDensityM4(
                rebuilt, tuple(arrays["density_normalizers"].tolist()),
                tuple(arrays["density_disagreements"].tolist()),
                settings.alpha, 0.25 / max(settings.partitions, 1),
            )
            density = continuous_density
            previous_coefficients = arrays["transport_coefficients"]
            total_work = WorkCounters(**metadata["total_work"])
            certificates = metadata["certificates"]
            round_diagnostics = metadata["round_diagnostics"]
            convergence_checkpoints = metadata["convergence_checkpoints"]
            update_diagnostics = metadata["update_diagnostics"]
            start_round = int(metadata["round_completed"])
            started = time.perf_counter() - float(metadata["cumulative_wall_time_seconds"])
            reporter.emit("checkpoint_resumed", round_completed=start_round)
    for round_index in range(start_round, settings.rounds):
        reporter.emit("round_start", round=round_index + 1, rounds=settings.rounds)
        with reporter.stage("inner_solve", round=round_index + 1):
            current = solver.solve(SolverRequest(
                weights=weights[free], warm_starts=warm,
                inner_steps=round_steps[round_index],
            ))
        total_work += current.work
        values = np.empty((len(weights), settings.objectives))
        values[corners], values[free] = corner_result.objectives, current.objectives
        convergence_checkpoints.append({
            "round": round_index,
            "phase": "pre_update",
            "cumulative_wall_time_seconds": time.perf_counter() - started,
            "weights": weights.tolist(),
            "objectives": values.tolist(),
        })
        old_density = density(diagnostic_points)
        update_started = time.perf_counter()
        old_reference = reference.copy()
        reconstruction_class = (
            RadialS4WendlandP2M4
            if settings.reconstruction_kind == "radial_s4"
            else LocalWendlandP2ND
        )
        reconstruction_arguments = (
            (settings.delta,) if settings.reconstruction_kind == "radial_s4" else ()
        )
        reconstruction = reconstruction_class(
            reference,
            values,
            *reconstruction_arguments,
            settings.reconstruction_stencil,
            settings.reconstruction_support_multiple,
        )
        reconstruction_nodes_history.append(reference.copy())
        reconstruction_values_history.append(values.copy())
        reconstruction_finished = time.perf_counter()
        if settings.density_representation == "continuous_reconstruction":
            with reporter.stage("density_normalization_cuda", round=round_index + 1):
                continuous_density = continuous_density.append_accelerated(
                    reconstruction,
                    samples=settings.density_normalization_samples,
                    seed=42001 + 2 * round_index,
                    device=settings.transport_device,
                    batch_size=min(4096, settings.transport_batch_size),
                )
            density = continuous_density
        else:
            raw = np.maximum(
                area_factor_nd(reconstruction, cache_mesh.uvw, 0.25 / settings.cache_level),
                1e-15,
            )
            caches.append(PiecewiseLinearDensityM4.from_area_samples(
                settings.cache_level, raw,
            ))
            density = DampedCacheDensityM4(tuple(caches), settings.alpha)
        representation_finished = time.perf_counter()
        with reporter.stage("transport_fit", round=round_index + 1):
            map_, fit_diagnostics = transport.fit(
                density, seed=41001 + round_index,
                initial_coefficients=previous_coefficients,
            )
        terminal_map = map_
        previous_coefficients = map_.coefficients.copy()
        fit_finished = time.perf_counter()
        with reporter.stage("independent_cuda_certificate", round=round_index + 1):
            certificate = certify_m4(
                map_,
                mesh,
                density,
                samples=(
                    settings.transport_certificate_samples_low,
                    settings.transport_certificate_samples_high,
                ),
                seed=51001 + 2 * round_index,
            )
            reference = map_.apply(mesh.uvw)
        certificate_finished = time.perf_counter()
        reference[corners] = mesh.uvw[corners]
        apply_finished = time.perf_counter()
        weights = settings.delta + (1.0 - 4.0 * settings.delta) * np.column_stack(
            (1.0 - reference.sum(axis=1), reference)
        )
        certificate.update(fit_diagnostics)
        if settings.density_representation == "continuous_reconstruction":
            with reporter.stage("density_diagnostic_cuda", round=round_index + 1):
                certificate["source_density_normalization_error"] = (
                    density.normalization_error_accelerated(
                        samples=settings.density_normalization_samples,
                        seed=52001 + round_index,
                        device=settings.transport_device,
                        batch_size=min(4096, settings.transport_batch_size),
                    )
                )
            certificate["component_normalization_disagreement"] = float(
                density.normalization_disagreements[-1]
            )
        certificate.update({
            "min_orientation_ratio": certificate["minimum_orientation_ratio"],
            "face_drift": certificate["maximum_face_drift"],
            "mass_defect": certificate["independent_mass_residual_high"],
            "max_cell_condition": certificate["maximum_cell_condition"],
        })
        certificates.append(certificate)
        update_diagnostics.append({
            "round": round_index + 1,
            "stage_wall_time_seconds": {
                "reconstruction": reconstruction_finished - update_started,
                "density_representation": representation_finished - reconstruction_finished,
                "transport_fit": fit_finished - representation_finished,
                "certificate": certificate_finished - fit_finished,
                "map_apply": apply_finished - certificate_finished,
                "total_update": apply_finished - update_started,
            },
            "density_change_sup": float(np.max(np.abs(density(diagnostic_points) - old_density))),
            "weight_displacement_max": float(
                np.max(np.linalg.norm(reference - old_reference, axis=1))
            ),
        })
        round_diagnostics.append(current.diagnostics)
        warm = current.decisions
        if checkpoint_dir is not None:
            with reporter.stage("checkpoint_commit", round=round_index + 1):
                save_round_checkpoint(
                    checkpoint_dir, round_completed=round_index + 1, settings=settings,
                    arrays={
                        "reference": reference, "weights": weights, "warm": warm,
                        "reconstruction_nodes": np.stack(reconstruction_nodes_history),
                        "reconstruction_values": np.stack(reconstruction_values_history),
                        "density_normalizers": np.asarray(continuous_density.normalizers),
                        "density_disagreements": np.asarray(
                            continuous_density.normalization_disagreements
                        ),
                        "transport_coefficients": previous_coefficients,
                    },
                    metadata={
                        "cumulative_wall_time_seconds": time.perf_counter() - started,
                        "total_work": total_work.as_dict(),
                        "certificates": certificates,
                        "round_diagnostics": round_diagnostics,
                        "convergence_checkpoints": convergence_checkpoints,
                        "update_diagnostics": update_diagnostics,
                    },
                )
        reporter.emit("round_complete", round=round_index + 1, rounds=settings.rounds)
    if terminal_map is None and previous_coefficients is not None:
        from surface.transport.cuda_certificate_m4 import tensorize_density_m4
        terminal_map = MoserMapM4(
            degree=settings.transport_degree, coefficients=previous_coefficients,
            density=density, flow_steps=settings.transport_flow_steps,
            device=settings.transport_device, batch_size=settings.transport_batch_size,
            tensor_density=tensorize_density_m4(
                density, device=__import__("torch").device(settings.transport_device),
                evaluation_batch_size=min(4096, settings.transport_batch_size),
            ),
        )
    with reporter.stage("terminal_inner_solve", round=settings.rounds):
        terminal = solver.solve(
            SolverRequest(
                weights=weights[free], warm_starts=warm,
                inner_steps=terminal_steps, terminal=True,
            )
        )
    total_work += terminal.work
    decisions = np.empty((len(weights), terminal.decisions.shape[1]))
    objectives = np.empty((len(weights), settings.objectives))
    decisions[corners], objectives[corners] = corner_result.decisions, corner_result.objectives
    decisions[free], objectives[free] = terminal.decisions, terminal.objectives
    convergence_checkpoints.append({
        "round": settings.rounds,
        "phase": "terminal",
        "cumulative_wall_time_seconds": time.perf_counter() - started,
        "weights": weights.tolist(),
        "objectives": objectives.tolist(),
    })
    if terminal_map is None:
        terminal_state = None
    elif settings.density_representation == "continuous_reconstruction":
        terminal_state = {
            "kind": "m4_bernstein_moser_continuous_density",
            "degree": np.asarray(terminal_map.degree),
            "coefficients": np.asarray(terminal_map.coefficients),
            "uniform_density": np.asarray(terminal_map.uniform_density),
            "flow_steps": np.asarray(terminal_map.flow_steps),
            "reconstruction_nodes": np.stack(reconstruction_nodes_history),
            "reconstruction_values": np.stack(reconstruction_values_history),
            "density_normalizers": np.asarray(continuous_density.normalizers),
            "density_normalization_disagreements": np.asarray(
                continuous_density.normalization_disagreements
            ),
            "density_finite_difference_step": np.asarray(
                continuous_density.finite_difference_step
            ),
            "alpha": np.asarray(settings.alpha),
        }
    else:
        terminal_state = {
            "kind": "m4_bernstein_moser_cached_density",
            "degree": np.asarray(terminal_map.degree),
            "coefficients": np.asarray(terminal_map.coefficients),
            "uniform_density": np.asarray(terminal_map.uniform_density),
            "flow_steps": np.asarray(terminal_map.flow_steps),
            "cache_level": np.asarray(settings.cache_level),
            "cache_values": np.stack([cache.values for cache in caches]),
            "cache_integrals": np.asarray([
                cache.unnormalized_integral for cache in caches
            ]),
            "alpha": np.asarray(settings.alpha),
        }
    return MethodResult(
        weights=weights,
        decisions=decisions,
        objectives=objectives,
        work=total_work,
        metadata={
            "algorithm": "surface",
            "dimension_path": (
                f"M=4 {settings.reconstruction_kind} + direct continuous "
                "damped density + S4-equivariant Bernstein-Moser"
                if settings.density_representation == "continuous_reconstruction"
                else "M=4 Wendland P2 + damped P1 cache + Bernstein-Moser"
            ),
            "transport_selection": {
                "variant": "ultra",
                "decision_artifact": (
                    "results/transport_ablation_m4/_campaigns/"
                    "20260915T221443665857Z-m4-exact-density-transport-refinement-v2/"
                    "decision.json"
                ),
            },
            "transport_certificates": certificates,
            "round_solver_diagnostics": round_diagnostics,
            "terminal_solver_diagnostics": terminal.diagnostics,
            "convergence_checkpoints": convergence_checkpoints,
            "update_diagnostics": update_diagnostics,
            "inner_solver_budget": _inner_budget_metadata(settings),
            "_terminal_transport_map": terminal_map,
            "_terminal_transport_state": terminal_state,
            "reporting_status": "development_not_reportable",
        },
    )



def _mnd_surface(solver: ScalarizedSolver, settings: GeneralSurfaceSettings) -> MethodResult:
    """Coarse dimension-general SURFACE path used by M=6 Fruit Tree."""
    if settings.transport_backend != "torch":
        raise UnsupportedSurfaceDimension("SURFACE M>=5 requires the Torch transport backend")
    started = time.perf_counter()
    weights = initial_weights(settings.objectives, settings.partitions, settings.delta)
    scale = 1.0 - settings.objectives * settings.delta
    base_barycentric = (weights - settings.delta) / scale
    base_reference = base_barycentric[:, 1:].copy()
    reference = base_reference.copy()
    corners = np.flatnonzero(np.max(base_barycentric, axis=1) >= 1.0 - 1e-12)
    mask = np.ones(len(weights), dtype=bool)
    mask[corners] = False
    free = np.flatnonzero(mask)
    if len(corners) != settings.objectives:
        raise RuntimeError("dimension-general reference grid has invalid corners")
    corner_steps, round_steps, terminal_steps = _inner_step_schedule(settings)
    corner_result = solver.solve(SolverRequest(
        weights=weights[corners], inner_steps=corner_steps,
    ))
    total_work = corner_result.work
    warm: Array | None = None
    caches: list[SampledShepardDensityND] = []
    cache_points = simplex_points(
        settings.density_cache_points,
        settings.objectives,
        seed=61001,
    )
    continuous_density = ContinuousReconstructionDensityND.empty(
        alpha=settings.alpha,
        objectives=settings.objectives,
        finite_difference_step=0.25 / settings.partitions,
    )
    density = (
        continuous_density
        if settings.density_representation == "continuous_reconstruction"
        else DampedSampledDensityND(tuple(caches), settings.alpha, settings.objectives)
    )
    reconstruction_nodes_history: list[Array] = []
    reconstruction_values_history: list[Array] = []
    transport = BernsteinMoserND(
        objectives=settings.objectives,
        degree=settings.transport_degree,
        collocation_points=settings.transport_collocation_points,
        flow_steps=settings.transport_flow_steps,
        regularization=settings.transport_regularization,
        linear_solver=settings.transport_linear_solver,
        device=settings.transport_device,
        batch_size=settings.transport_batch_size,
        collocation_scheme=settings.transport_collocation_scheme,
        face_fraction=settings.transport_face_fraction,
        face_concentration=settings.transport_face_concentration,
        enforce_permutation_equivariance=(
            settings.transport_enforce_permutation_equivariance
        ),
        lsqr_atol=settings.transport_lsqr_atol,
        lsqr_btol=settings.transport_lsqr_btol,
        lsqr_iteration_limit=settings.transport_lsqr_iteration_limit,
    )
    certificates, round_diagnostics = [], []
    convergence_checkpoints, update_diagnostics = [], []
    terminal_map = None
    for round_index in range(settings.rounds):
        current = solver.solve(SolverRequest(
            weights=weights[free], warm_starts=warm,
            inner_steps=round_steps[round_index],
        ))
        total_work += current.work
        values = np.empty((len(weights), settings.objectives))
        values[corners], values[free] = corner_result.objectives, current.objectives
        convergence_checkpoints.append({
            "round": round_index,
            "phase": "pre_update",
            "cumulative_wall_time_seconds": time.perf_counter() - started,
            "weights": weights.tolist(),
            "objectives": values.tolist(),
        })
        update_started = time.perf_counter()
        old_reference = reference.copy()
        old_density_values = density(cache_points)
        reconstruction = LocalWendlandP2ND(
            reference,
            values,
            settings.reconstruction_stencil,
            settings.reconstruction_support_multiple,
        )
        reconstruction_nodes_history.append(reference.copy())
        reconstruction_values_history.append(values.copy())
        if settings.density_representation == "continuous_reconstruction":
            continuous_density = continuous_density.append(
                reconstruction,
                samples=settings.density_normalization_samples,
                seed=62001 + 2 * round_index,
            )
            density = continuous_density
        else:
            raw = np.maximum(
                area_factor_nd(
                    reconstruction,
                    cache_points,
                    0.25 / settings.partitions,
                ),
                1e-15,
            )
            caches.append(SampledShepardDensityND.from_area_samples(
                cache_points,
                raw,
                objectives=settings.objectives,
                neighbors=min(12, settings.density_cache_points),
            ))
            density = DampedSampledDensityND(
                tuple(caches), settings.alpha, settings.objectives,
            )
        reconstruction_finished = time.perf_counter()
        terminal_map, fit_diagnostics = transport.fit(
            density, seed=71001 + round_index,
        )
        fit_finished = time.perf_counter()
        certificate = certify_nd(
            terminal_map,
            base_reference,
            density,
            samples=(
                settings.transport_certificate_samples_low,
                settings.transport_certificate_samples_high,
            ),
            seed=81001 + 2 * round_index,
        )
        certificate_finished = time.perf_counter()
        reference = terminal_map.apply(base_reference)
        reference[corners] = base_reference[corners]
        barycentric = np.column_stack((1.0 - reference.sum(axis=1), reference))
        minimum_barycentric = float(np.min(barycentric))
        if minimum_barycentric < -1e-8:
            raise RuntimeError(
                f"dimension-general transport left simplex by {minimum_barycentric:.3e}"
            )
        barycentric = np.maximum(barycentric, 0.0)
        barycentric /= barycentric.sum(axis=1, keepdims=True)
        reference = barycentric[:, 1:]
        weights = settings.delta + scale * barycentric
        apply_finished = time.perf_counter()
        certificate.update(fit_diagnostics)
        certificate.update({
            "min_orientation_ratio": certificate["minimum_orientation_ratio"],
            "face_drift": certificate["maximum_face_drift"],
            "mass_defect": certificate["independent_mass_residual_high"],
            "max_cell_condition": certificate["maximum_cell_condition"],
        })
        if settings.density_representation == "continuous_reconstruction":
            certificate["source_density_normalization_error"] = density.normalization_error(
                samples=settings.density_normalization_samples,
                seed=63001 + round_index,
            )
            certificate["component_normalization_disagreement"] = float(
                density.normalization_disagreements[-1]
            )
        certificates.append(certificate)
        update_diagnostics.append({
            "round": round_index + 1,
            "density_change_sup": float(np.max(np.abs(
                density(cache_points) - old_density_values
            ))),
            "weight_displacement_max": float(np.max(np.linalg.norm(
                reference - old_reference, axis=1,
            ))),
            "stage_wall_time_seconds": {
                "reconstruction_and_cache": reconstruction_finished - update_started,
                "transport_fit": fit_finished - reconstruction_finished,
                "certificate": certificate_finished - fit_finished,
                "map_apply": apply_finished - certificate_finished,
                "total_update": apply_finished - update_started,
            },
        })
        round_diagnostics.append(current.diagnostics)
        warm = current.decisions
    terminal = solver.solve(SolverRequest(
        weights=weights[free], warm_starts=warm, terminal=True,
        inner_steps=terminal_steps,
    ))
    total_work += terminal.work
    decisions = np.empty((len(weights), terminal.decisions.shape[1]))
    objectives = np.empty((len(weights), settings.objectives))
    decisions[corners], objectives[corners] = corner_result.decisions, corner_result.objectives
    decisions[free], objectives[free] = terminal.decisions, terminal.objectives
    convergence_checkpoints.append({
        "round": settings.rounds,
        "phase": "terminal",
        "cumulative_wall_time_seconds": time.perf_counter() - started,
        "weights": weights.tolist(),
        "objectives": objectives.tolist(),
    })
    return MethodResult(
        weights=weights,
        decisions=decisions,
        objectives=objectives,
        work=total_work,
        metadata={
            "algorithm": "surface",
            "dimension_path": (
                f"M={settings.objectives} Wendland P2 + direct continuous alpha-damped density "
                "+ degree-matched dimension-general Bernstein-Moser"
                if settings.density_representation == "continuous_reconstruction"
                else f"M={settings.objectives} Wendland P2 + sampled damped density "
                "+ coarse dimension-general Bernstein-Moser"
            ),
            "transport_certificates": certificates,
            "round_solver_diagnostics": round_diagnostics,
            "terminal_solver_diagnostics": terminal.diagnostics,
            "convergence_checkpoints": convergence_checkpoints,
            "update_diagnostics": update_diagnostics,
            "inner_solver_budget": _inner_budget_metadata(settings),
            "_terminal_transport_map": terminal_map,
            "_terminal_transport_state": None if terminal_map is None else (
                {
                    "kind": "nd_bernstein_moser_continuous_density",
                    "degree": np.asarray(terminal_map.degree),
                    "coefficients": np.asarray(terminal_map.coefficients),
                    "uniform_density": np.asarray(terminal_map.uniform_density),
                    "flow_steps": np.asarray(terminal_map.flow_steps),
                    "reconstruction_nodes": np.stack(reconstruction_nodes_history),
                    "reconstruction_values": np.stack(reconstruction_values_history),
                    "density_normalizers": np.asarray(continuous_density.normalizers),
                    "density_normalization_disagreements": np.asarray(
                        continuous_density.normalization_disagreements
                    ),
                    "density_finite_difference_step": np.asarray(
                        continuous_density.finite_difference_step
                    ),
                    "alpha": np.asarray(settings.alpha),
                }
                if settings.density_representation == "continuous_reconstruction"
                else {
                    "kind": "nd_bernstein_moser_cached_density",
                    "degree": np.asarray(terminal_map.degree),
                    "coefficients": np.asarray(terminal_map.coefficients),
                    "uniform_density": np.asarray(terminal_map.uniform_density),
                    "flow_steps": np.asarray(terminal_map.flow_steps),
                    "cache_points": cache_points,
                    "cache_values": np.stack([cache.values for cache in caches]),
                    "cache_unnormalized_means": np.asarray([
                        cache.unnormalized_mean for cache in caches
                    ]),
                    "alpha": np.asarray(settings.alpha),
                }
            ),
            "reporting_status": "preliminary_high_dimensional_policy_experiment",
        },
    )

def run_surface_shared(
    solver: ScalarizedSolver, settings: GeneralSurfaceSettings, *,
    checkpoint_dir: Path | None = None, resume: bool = True,
    heartbeat_seconds: float = 60.0,
) -> MethodResult:
    if settings.objectives == 2:
        return _m2_surface(solver, settings)
    if settings.objectives == 3:
        return _m3_surface(solver, settings)
    if settings.objectives == 4:
        return _m4_surface(
            solver, settings, checkpoint_dir=checkpoint_dir, resume=resume,
            heartbeat_seconds=heartbeat_seconds,
        )
    if settings.objectives >= 5:
        return _mnd_surface(solver, settings)
    raise UnsupportedSurfaceDimension(
        "unsupported SURFACE objective dimension"
    )
