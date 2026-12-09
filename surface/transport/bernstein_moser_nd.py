"""Dimension-general face-preserving Bernstein--Moser transport for M>=5."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
from math import factorial
from typing import Callable

import numpy as np
from scipy.stats import gamma as gamma_distribution, qmc
from scipy.sparse.linalg import lsqr
import torch

Array = np.ndarray
Density = Callable[[Array], Array]


def _compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    if parts == 1:
        return [(total,)]
    return [
        (head,) + tail
        for head in range(total + 1)
        for tail in _compositions(total - head, parts - 1)
    ]


def simplex_points(count: int, objectives: int, *, seed: int) -> Array:
    if count < 1 or objectives < 2:
        raise ValueError("invalid simplex sample request")
    uniform = qmc.Sobol(objectives, scramble=True, seed=seed).random(count)
    exponential = -np.log(np.clip(uniform, np.finfo(float).tiny, 1.0))
    barycentric = exponential / exponential.sum(axis=1, keepdims=True)
    return barycentric[:, 1:]


def _sobol_dirichlet(count: int, dimension: int, *, seed: int) -> Array:
    if count <= 0:
        return np.empty((0, dimension))
    power = int(np.ceil(np.log2(count)))
    uniform = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(power)[:count]
    exponential = -np.log(np.clip(uniform, np.finfo(float).tiny, 1.0))
    return exponential / exponential.sum(axis=1, keepdims=True)


def face_enriched_simplex_points_nd(
    count: int, objectives: int, *, seed: int,
) -> tuple[Array, dict]:
    """Dense independently located cloud, balanced across coordinate permutations."""
    permutation_count = factorial(objectives)
    if objectives < 5 or objectives > 6 or count < permutation_count:
        raise ValueError("permutation-balanced collocation supports M=5 or M=6")
    interior_count = count // 2
    face_total = 3 * count // 8
    ridge_total = count - interior_count - face_total
    clouds = [_sobol_dirichlet(interior_count, objectives, seed=seed)]
    face_counts = [
        face_total // objectives + (axis < face_total % objectives)
        for axis in range(objectives)
    ]
    for axis, size in enumerate(face_counts):
        reduced = _sobol_dirichlet(size, objectives - 1, seed=seed + 101 + axis)
        barycentric = np.zeros((size, objectives))
        barycentric[:, [slot for slot in range(objectives) if slot != axis]] = reduced
        clouds.append(barycentric)
    ridges = list(combinations(range(objectives), 2))
    ridge_counts = [
        ridge_total // len(ridges) + (slot < ridge_total % len(ridges))
        for slot in range(len(ridges))
    ]
    for slot, ((first, second), size) in enumerate(zip(ridges, ridge_counts)):
        reduced = _sobol_dirichlet(size, objectives - 2, seed=seed + 211 + slot)
        barycentric = np.zeros((size, objectives))
        retained = [axis for axis in range(objectives) if axis not in (first, second)]
        barycentric[:, retained] = reduced
        clouds.append(barycentric)
    barycentric = np.concatenate(clouds, axis=0)
    all_permutations = tuple(permutations(range(objectives)))
    rng = np.random.default_rng(seed + 307)
    barycentric = barycentric[rng.permutation(len(barycentric))]
    permutation_ids = np.arange(count) % permutation_count
    rng.shuffle(permutation_ids)
    balanced = np.empty_like(barycentric)
    for index, permutation_id in enumerate(permutation_ids):
        balanced[index] = barycentric[index, all_permutations[permutation_id]]
    counts = np.bincount(permutation_ids, minlength=permutation_count)
    return balanced[:, 1:], {
        "interior_points": interior_count,
        "face_points": face_total,
        "ridge_points": ridge_total,
        "permutation_count_min": int(counts.min()),
        "permutation_count_max": int(counts.max()),
    }


def near_face_no_rejection_simplex_points_nd(
    count: int,
    objectives: int,
    *,
    seed: int,
    face_fraction: float = 0.35,
    face_concentration: float = 0.25,
) -> tuple[Array, dict]:
    """Generate a dense, permutation-balanced cloud without rejection.

    Interior points are direct Dirichlet(1) transforms. Near-face points are
    direct Dirichlet transforms with one declared concentration below one.
    Every generated point is accepted exactly once.
    """
    permutation_count = factorial(objectives)
    if objectives < 5 or objectives > 6 or count < permutation_count:
        raise ValueError("permutation-balanced collocation supports M=5 or M=6")
    if not 0.0 <= face_fraction <= 1.0 or not 0.0 < face_concentration < 1.0:
        raise ValueError("invalid no-rejection near-face sampling settings")
    near_face_count = int(round(face_fraction * count))
    interior_count = count - near_face_count
    clouds = [_sobol_dirichlet(interior_count, objectives, seed=seed)]
    face_counts = [
        near_face_count // objectives + (axis < near_face_count % objectives)
        for axis in range(objectives)
    ]
    tiny = np.finfo(float).tiny
    for axis, size in enumerate(face_counts):
        if size == 0:
            continue
        power = int(np.ceil(np.log2(size)))
        uniforms = qmc.Sobol(
            objectives, scramble=True, seed=seed + 101 + axis,
        ).random_base2(power)[:size]
        shapes = np.ones(objectives)
        shapes[axis] = face_concentration
        gamma_values = gamma_distribution.ppf(
            np.clip(uniforms, tiny, 1.0 - np.finfo(float).eps),
            a=shapes[None, :],
        )
        clouds.append(gamma_values / gamma_values.sum(axis=1, keepdims=True))
    barycentric = np.concatenate(clouds, axis=0)
    all_permutations = tuple(permutations(range(objectives)))
    rng = np.random.default_rng(seed + 307)
    barycentric = barycentric[rng.permutation(len(barycentric))]
    permutation_ids = np.arange(count) % permutation_count
    rng.shuffle(permutation_ids)
    balanced = np.empty_like(barycentric)
    for index, permutation_id in enumerate(permutation_ids):
        balanced[index] = barycentric[index, all_permutations[permutation_id]]
    counts = np.bincount(permutation_ids, minlength=permutation_count)
    return balanced[:, 1:], {
        "interior_points": interior_count,
        "face_points": near_face_count,
        "ridge_points": 0,
        "near_face_fraction": face_fraction,
        "near_face_concentration": face_concentration,
        "sampling_candidates_generated": count,
        "sampling_points_accepted": count,
        "sampling_rejections": 0,
        "permutation_count_min": int(counts.min()),
        "permutation_count_max": int(counts.max()),
    }


def _monomial(lam: Array, powers: tuple[int, ...]) -> Array:
    result = np.ones(len(lam))
    for axis, power in enumerate(powers):
        if power:
            result *= lam[:, axis] ** power
    return result


def _monomial_derivative(
    lam: Array, powers: tuple[int, ...], intrinsic_axis: int,
) -> Array:
    result = np.zeros(len(lam))
    for barycentric_axis, derivative in ((0, -1.0), (intrinsic_axis + 1, 1.0)):
        if powers[barycentric_axis]:
            reduced = list(powers)
            coefficient = derivative * reduced[barycentric_axis]
            reduced[barycentric_axis] -= 1
            result += coefficient * _monomial(lam, tuple(reduced))
    return result


def field_matrix_nd(
    degree: int,
    points: Array,
    *,
    include_divergences: bool = True,
    include_fields: bool = True,
) -> tuple[Array | None, Array | None]:
    """Return divergence and vector-field matrices for any simplex dimension."""
    x = np.atleast_2d(np.asarray(points, dtype=float))
    dimension = x.shape[1]
    objectives = dimension + 1
    if degree < 2 or (not include_divergences and not include_fields):
        raise ValueError("invalid Bernstein basis request")
    lam = np.column_stack((1.0 - x.sum(axis=1), x))
    if np.min(lam) < -1e-5:
        raise ValueError("Bernstein field evaluated outside the simplex")
    lam = np.maximum(lam, 0.0)
    fields: list[Array] = []
    divergences: list[Array] = []
    for powers in _compositions(degree - 2, objectives):
        coefficient = factorial(degree - 2)
        for power in powers:
            coefficient /= factorial(power)
        polynomial = coefficient * _monomial(lam, powers)
        derivatives = [
            coefficient * _monomial_derivative(lam, powers, axis)
            for axis in range(dimension)
        ] if include_divergences else None
        # Omit the last barycentric generator; the common gauge is redundant.
        for generator in range(dimension):
            field = np.empty((len(x), dimension)) if include_fields else None
            divergence = np.zeros(len(x)) if include_divergences else None
            for axis in range(dimension):
                barycentric_axis = axis + 1
                indicator = 1.0 if barycentric_axis == generator else 0.0
                amplitude = lam[:, barycentric_axis] * (
                    indicator - lam[:, generator]
                )
                if include_fields:
                    field[:, axis] = amplitude * polynomial
                if include_divergences:
                    d_lam_generator = (
                        -1.0 if generator == 0
                        else (1.0 if generator == barycentric_axis else 0.0)
                    )
                    d_amplitude = (
                        indicator - lam[:, generator]
                        - lam[:, barycentric_axis] * d_lam_generator
                    )
                    divergence += d_amplitude * polynomial + amplitude * derivatives[axis]
            if include_fields:
                fields.append(field)
            if include_divergences:
                divergences.append(divergence)
    return (
        np.column_stack(divergences) if include_divergences else None,
        np.stack(fields, axis=2) if include_fields else None,
    )


def project_permutation_equivariant_coefficients(
    objectives: int, degree: int, coefficients: Array,
) -> Array:
    """Orthogonally average a Bernstein field over the exact coordinate action."""
    if objectives > 6:
        raise ValueError("exact permutation projection is limited to M<=6")
    dimension = objectives - 1
    powers = _compositions(degree - 2, objectives)
    lookup = {alpha: index for index, alpha in enumerate(powers)}
    source = np.asarray(coefficients, dtype=float).reshape(len(powers), dimension)
    projected = np.zeros_like(source)
    all_permutations = tuple(permutations(range(objectives)))
    for permutation in all_permutations:
        inverse = np.argsort(permutation)
        for alpha_index, alpha in enumerate(powers):
            mapped_alpha = tuple(alpha[inverse[axis]] for axis in range(objectives))
            mapped_index = lookup[mapped_alpha]
            for generator in range(dimension):
                mapped_generator = permutation[generator]
                value = source[alpha_index, generator]
                if mapped_generator < dimension:
                    projected[mapped_index, mapped_generator] += value
                else:
                    projected[mapped_index, :] -= value
    projected /= float(len(all_permutations))
    return projected.reshape(-1)


def permutation_equivariance_error(
    objectives: int, degree: int, coefficients: Array, points: Array,
) -> float:
    """Held-out maximum error in B(P lambda)=P B(lambda)."""
    dimension = objectives - 1
    sample = np.atleast_2d(np.asarray(points, dtype=float))
    _, fields = field_matrix_nd(degree, sample, include_divergences=False)
    intrinsic = np.einsum("ndc,c->nd", fields, coefficients)
    full = np.column_stack((-intrinsic.sum(axis=1), intrinsic))
    barycentric = np.column_stack((1.0 - sample.sum(axis=1), sample))
    worst = 0.0
    for permutation in permutations(range(objectives)):
        permuted_points = barycentric[:, permutation][:, 1:]
        _, permuted_fields = field_matrix_nd(
            degree, permuted_points, include_divergences=False,
        )
        transformed_intrinsic = np.einsum(
            "ndc,c->nd", permuted_fields, coefficients,
        )
        transformed_full = np.column_stack((
            -transformed_intrinsic.sum(axis=1), transformed_intrinsic,
        ))
        worst = max(worst, float(np.max(np.abs(
            transformed_full - full[:, permutation]
        ))))
    return worst


def _torch_basis(degree: int, points: torch.Tensor) -> torch.Tensor:
    dimension = points.shape[1]
    lam = torch.column_stack((1.0 - points.sum(dim=1), points))
    if bool(torch.any(lam < -1e-5)):
        raise RuntimeError("Bernstein flow left the simplex")
    lam = torch.clamp_min(lam, 0.0)
    powers = _compositions(degree - 2, dimension + 1)
    coefficients = []
    for alpha in powers:
        coefficient = factorial(degree - 2)
        for power in alpha:
            coefficient /= factorial(power)
        coefficients.append(coefficient)
    exponents = torch.as_tensor(powers, dtype=points.dtype, device=points.device)
    scales = torch.as_tensor(coefficients, dtype=points.dtype, device=points.device)
    return torch.prod(lam[:, None, :].pow(exponents[None, :, :]), dim=2) * scales


def _torch_velocity(
    degree: int, points: torch.Tensor, coefficients: torch.Tensor,
) -> torch.Tensor:
    dimension = points.shape[1]
    basis = _torch_basis(degree, points)
    potentials = basis @ coefficients.reshape(basis.shape[1], dimension)
    lam = torch.column_stack((1.0 - points.sum(dim=1), points))
    outputs = []
    for axis in range(dimension):
        barycentric_axis = axis + 1
        indicator = torch.zeros(
            dimension, dtype=points.dtype, device=points.device,
        )
        if barycentric_axis < dimension:
            indicator[barycentric_axis] = 1.0
        amplitudes = lam[:, barycentric_axis, None] * (
            indicator[None, :] - lam[:, :dimension]
        )
        outputs.append(torch.sum(amplitudes * potentials, dim=1))
    return torch.stack(outputs, dim=1)


@dataclass(frozen=True)
class MoserMapND:
    degree: int
    coefficients: Array
    density: Density
    flow_steps: int
    objectives: int
    device: str = "cuda"
    batch_size: int = 8192

    @property
    def uniform_density(self) -> float:
        return float(factorial(self.objectives - 1))

    def apply(self, points: Array) -> Array:
        source = np.atleast_2d(np.asarray(points, dtype=float))
        if source.shape[1] != self.objectives - 1:
            raise ValueError("reference points have the wrong simplex dimension")
        device = torch.device(self.device)
        coefficients = torch.as_tensor(
            self.coefficients, dtype=torch.float64, device=device,
        )
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(source), self.batch_size):
                moving = torch.as_tensor(
                    source[start:start + self.batch_size],
                    dtype=torch.float64,
                    device=device,
                ).clone()
                initial_barycentric = torch.column_stack((
                    1.0 - moving.sum(dim=1), moving,
                ))
                if float(torch.min(initial_barycentric)) < -1e-12:
                    raise ValueError("reference points lie outside the simplex")
                locked_faces = torch.abs(initial_barycentric) <= 1e-14
                for step in range(self.flow_steps):
                    velocity = _torch_velocity(self.degree, moving, coefficients)
                    path_position = step / self.flow_steps
                    target = torch.as_tensor(
                        np.asarray(self.density(moving.cpu().numpy()), dtype=float),
                        dtype=torch.float64,
                        device=device,
                    )
                    path_density = (
                        (1.0 - path_position) * self.uniform_density
                        + path_position * target
                    )
                    moving = moving + velocity / torch.clamp_min(
                        path_density[:, None], 1e-12,
                    ) / self.flow_steps
                    barycentric = torch.column_stack((
                        1.0 - moving.sum(dim=1), moving,
                    ))
                    # The Bernstein field is face tangent analytically, but a
                    # long explicit flow can accumulate roundoff in coordinates
                    # that start exactly on a face. Integrate those points in
                    # their reduced barycentric face by locking the same zero
                    # coordinates after every step. This does not clip an
                    # interior departure or change face membership.
                    barycentric = torch.where(
                        locked_faces, torch.zeros_like(barycentric), barycentric,
                    )
                    if float(torch.min(barycentric)) < -1e-5:
                        raise RuntimeError("dimension-general Moser flow left the simplex")
                    total = barycentric.sum(dim=1, keepdim=True)
                    if float(torch.min(total)) <= 0.0:
                        raise RuntimeError("dimension-general Moser flow became degenerate")
                    barycentric = barycentric / total
                    moving = barycentric[:, 1:]
                outputs.append(moving.cpu().numpy())
        return np.concatenate(outputs, axis=0)


@dataclass
class BernsteinMoserND:
    objectives: int
    degree: int
    collocation_points: int
    flow_steps: int
    regularization: float = 1e-10
    linear_solver: str = "regularized_normal"
    device: str = "cuda"
    batch_size: int = 8192
    collocation_scheme: str = "sobol_interior"
    face_fraction: float = 0.35
    face_concentration: float = 0.25
    enforce_permutation_equivariance: bool = False
    lsqr_atol: float = 1e-12
    lsqr_btol: float = 1e-12
    lsqr_iteration_limit: int | None = None

    def __post_init__(self) -> None:
        if (
            self.objectives < 5 or self.degree < 2
            or self.collocation_points < 1 or self.flow_steps < 1
            or self.regularization <= 0.0 or self.batch_size < 1
        ):
            raise ValueError("invalid dimension-general Bernstein--Moser settings")
        if self.linear_solver not in {"regularized_normal", "column_scaled_ridge", "column_scaled_lsqr"}:
            raise ValueError("unsupported dimension-general linear solver")
        if self.collocation_scheme not in {
            "sobol_interior", "face_enriched_permutation_balanced",
            "near_face_no_rejection_permutation_balanced",
        }:
            raise ValueError("unsupported dimension-general collocation scheme")
        if (
            self.enforce_permutation_equivariance
            and self.collocation_scheme == "sobol_interior"
        ):
            raise ValueError("equivariance projection requires balanced collocation")
        if not 0.0 <= self.face_fraction <= 1.0 or not 0.0 < self.face_concentration < 1.0:
            raise ValueError("invalid no-rejection near-face sampling settings")
        if self.enforce_permutation_equivariance and self.objectives > 6:
            raise ValueError("exact permutation projection is limited to M<=6")
        if self.lsqr_atol <= 0.0 or self.lsqr_btol <= 0.0:
            raise ValueError("LSQR tolerances must be positive")
        selected = torch.device(self.device)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA transport requested but unavailable")

    def fit(self, density: Density, *, seed: int) -> tuple[MoserMapND, dict]:
        if self.collocation_scheme == "face_enriched_permutation_balanced":
            collocation, collocation_diagnostics = face_enriched_simplex_points_nd(
                self.collocation_points, self.objectives, seed=seed,
            )
        elif self.collocation_scheme == "near_face_no_rejection_permutation_balanced":
            collocation, collocation_diagnostics = near_face_no_rejection_simplex_points_nd(
                self.collocation_points, self.objectives, seed=seed,
                face_fraction=self.face_fraction,
                face_concentration=self.face_concentration,
            )
        else:
            collocation = simplex_points(
                self.collocation_points, self.objectives, seed=seed,
            )
            collocation_diagnostics = {
                "interior_points": self.collocation_points,
                "face_points": 0, "ridge_points": 0,
                "permutation_count_min": 0, "permutation_count_max": 0,
            }
        target = np.asarray(density(collocation), dtype=float)
        if target.shape != (len(collocation),) or np.any(target <= 0.0) or not np.all(np.isfinite(target)):
            raise ValueError("transport density must be finite and positive")
        matrix, _ = field_matrix_nd(
            self.degree, collocation, include_fields=False,
        )
        uniform_density = float(factorial(self.objectives - 1))
        normalization_points = simplex_points(
            min(16384, max(4096, self.collocation_points // 2)),
            self.objectives, seed=seed + 991,
        )
        shift = float(np.mean(np.asarray(density(normalization_points))) - uniform_density)
        response_numpy = uniform_density - target + shift
        solve_diagnostics = {}
        if self.linear_solver == "column_scaled_lsqr":
            column_scale = np.sqrt(np.mean(matrix**2, axis=0))
            column_scale = np.maximum(column_scale, 1.0e-12)
            normalized = matrix / column_scale
            scale = np.sqrt(float(len(normalized)))
            augmented = np.vstack((
                normalized / scale,
                np.sqrt(self.regularization) * np.eye(normalized.shape[1]),
            ))
            augmented_rhs = np.concatenate((
                response_numpy / scale, np.zeros(normalized.shape[1]),
            ))
            iteration_limit = self.lsqr_iteration_limit or 8 * matrix.shape[1]
            solution = lsqr(
                augmented, augmented_rhs, atol=self.lsqr_atol, btol=self.lsqr_btol,
                iter_lim=iteration_limit, show=False,
            )
            coefficients = solution[0] / column_scale
            solve_diagnostics = {
                "lsqr_stop_code": int(solution[1]),
                "lsqr_iterations": int(solution[2]),
                "lsqr_residual_norm": float(solution[3]),
                "lsqr_normal_residual_norm": float(solution[4]),
                "lsqr_condition_estimate": float(solution[6]),
            }
        else:
            device = torch.device(self.device)
            design = torch.as_tensor(matrix, dtype=torch.float64, device=device)
            response = torch.as_tensor(response_numpy, dtype=torch.float64, device=device)
            if self.linear_solver == "regularized_normal":
                gram = design.T @ design
                gram.diagonal().add_(self.regularization)
                coefficient_tensor = torch.linalg.solve(gram, design.T @ response)
            else:
                column_scale = torch.sqrt(torch.mean(design.square(), dim=0)).clamp_min(1e-12)
                normalized = design / column_scale
                gram = normalized.T @ normalized / len(design)
                gram.diagonal().add_(self.regularization)
                rhs = normalized.T @ response / len(design)
                coefficient_tensor = torch.linalg.solve(gram, rhs) / column_scale
            coefficients = coefficient_tensor.detach().cpu().numpy()
        if self.enforce_permutation_equivariance:
            coefficients = project_permutation_equivariant_coefficients(
                self.objectives, self.degree, coefficients,
            )
        map_ = MoserMapND(
            degree=self.degree,
            coefficients=coefficients,
            density=density,
            flow_steps=self.flow_steps,
            objectives=self.objectives,
            device=self.device,
            batch_size=self.batch_size,
        )
        heldout = simplex_points(
            min(8192, self.collocation_points), self.objectives, seed=seed + 1,
        )
        held_matrix, _ = field_matrix_nd(
            self.degree, heldout, include_fields=False,
        )
        held_rhs = uniform_density - np.asarray(density(heldout)) + shift
        equivariance_error = None
        if self.enforce_permutation_equivariance:
            equivariance_error = permutation_equivariance_error(
                self.objectives, self.degree, coefficients,
                simplex_points(16, self.objectives, seed=seed + 2),
            )
        heldout_residual = held_matrix @ coefficients - held_rhs
        heldout_absolute_linf = float(np.max(np.abs(heldout_residual)))
        heldout_relative_l2 = float(
            np.linalg.norm(heldout_residual) / max(np.linalg.norm(held_rhs), 1.0e-15)
        )
        heldout_relative_linf = float(
            heldout_absolute_linf / max(np.max(np.abs(held_rhs)), 1.0e-15)
        )
        return map_, {
            "compatibility_shift": shift,
            "linear_solver": self.linear_solver,
            "collocation_scheme": self.collocation_scheme,
            "permutation_projection_enabled": self.enforce_permutation_equivariance,
            "heldout_permutation_equivariance_error": equivariance_error,
            **collocation_diagnostics,
            **solve_diagnostics,
            "heldout_divergence_error": heldout_relative_l2,
            "heldout_relative_divergence_l2": heldout_relative_l2,
            "heldout_relative_divergence_linf": heldout_relative_linf,
            "heldout_absolute_divergence_linf": heldout_absolute_linf,
        }


def _map_quality(
    map_: MoserMapND, density: Density, *, samples: int, seed: int,
) -> dict:
    points = simplex_points(samples * 2, map_.objectives, seed=seed)
    barycentric = np.column_stack((1.0 - points.sum(axis=1), points))
    points = points[np.min(barycentric, axis=1) > 1e-5][:samples]
    if len(points) < samples:
        raise RuntimeError("insufficient interior certificate points")
    epsilon = 2e-6
    dimension = map_.objectives - 1
    jacobian = np.empty((samples, dimension, dimension))
    for axis in range(dimension):
        perturbation = np.zeros_like(points)
        perturbation[:, axis] = epsilon
        jacobian[:, :, axis] = (
            map_.apply(points + perturbation) - map_.apply(points - perturbation)
        ) / (2.0 * epsilon)
    determinants = np.linalg.det(jacobian)
    mapped = map_.apply(points)
    ratio = np.asarray(density(mapped)) * np.abs(determinants) / map_.uniform_density
    return {
        "minimum_orientation_ratio": float(np.min(determinants)),
        "maximum_cell_condition": float(np.max(np.linalg.cond(jacobian))),
        "independent_mass_residual": float(np.max(np.abs(ratio - 1.0))),
    }


def certify_nd(
    map_: MoserMapND,
    reference_points: Array,
    density: Density,
    *,
    samples: tuple[int, int],
    seed: int,
) -> dict:
    low = _map_quality(map_, density, samples=samples[0], seed=seed)
    high = _map_quality(map_, density, samples=samples[1], seed=seed + 1)
    start = np.column_stack((
        1.0 - np.asarray(reference_points).sum(axis=1), reference_points,
    ))
    end_points = map_.apply(reference_points)
    end = np.column_stack((1.0 - end_points.sum(axis=1), end_points))
    on_face = np.isclose(start, 0.0)
    face_drift = float(np.max(np.abs(end[on_face]))) if np.any(on_face) else 0.0
    return {
        "minimum_orientation_ratio": high["minimum_orientation_ratio"],
        "maximum_cell_condition": high["maximum_cell_condition"],
        "maximum_face_drift": face_drift,
        "independent_mass_residual_low": low["independent_mass_residual"],
        "independent_mass_residual_high": high["independent_mass_residual"],
        "mass_refinement_disagreement": abs(
            low["independent_mass_residual"] - high["independent_mass_residual"]
        ),
    }
