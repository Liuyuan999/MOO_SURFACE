"""Face-preserving Bernstein--Moser transport on the three-simplex (M=4)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import factorial
from typing import Callable

import numpy as np
from scipy.stats import qmc
from scipy.sparse.linalg import lsqr
try:
    import torch
except ImportError:  # Independent certificates do not require PyTorch.
    torch = None

from surface.geometry.simplex_m4 import simplex_face_drift_m4, tetrahedron_quality
from surface.transport.density_m4 import (
    DampedCacheDensityM4, TorchDampedCacheDensityM4,
)

Array = np.ndarray
Density = Callable[[Array], Array]


def simplex_points(count: int, *, seed: int) -> Array:
    """Deterministic scrambled-Sobol Dirichlet(1,1,1,1) points."""
    if count < 1:
        raise ValueError("count must be positive")
    uniform = qmc.Sobol(4, scramble=True, seed=seed).random(count)
    exponential = -np.log(np.clip(uniform, np.finfo(float).tiny, 1.0))
    barycentric = exponential / exponential.sum(axis=1, keepdims=True)
    return barycentric[:, 1:]


S4_PERMUTATIONS = tuple(permutations(range(4)))


def _sobol_dirichlet(count: int, dimension: int, *, seed: int) -> Array:
    if count <= 0:
        return np.empty((0, dimension))
    power = int(np.ceil(np.log2(count)))
    uniform = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(power)[:count]
    exponential = -np.log(np.clip(uniform, np.finfo(float).tiny, 1.0))
    return exponential / exponential.sum(axis=1, keepdims=True)


def face_enriched_simplex_points_m4(count: int, *, seed: int) -> tuple[Array, dict]:
    """Dense S4-balanced cloud with independent interior, face, and edge sites."""
    if count < 24:
        raise ValueError("S4-balanced M=4 collocation requires at least 24 points")
    interior_count = count // 2
    face_total = 3 * count // 8
    edge_total = count - interior_count - face_total
    clouds = [_sobol_dirichlet(interior_count, 4, seed=seed)]
    face_counts = [face_total // 4 + (axis < face_total % 4) for axis in range(4)]
    for axis, size in enumerate(face_counts):
        reduced = _sobol_dirichlet(size, 3, seed=seed + 101 + axis)
        barycentric = np.zeros((size, 4))
        barycentric[:, [slot for slot in range(4) if slot != axis]] = reduced
        clouds.append(barycentric)
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    edge_counts = [edge_total // 6 + (slot < edge_total % 6) for slot in range(6)]
    for slot, ((first, second), size) in enumerate(zip(edges, edge_counts)):
        reduced = _sobol_dirichlet(size, 2, seed=seed + 211 + slot)
        barycentric = np.zeros((size, 4))
        barycentric[:, [first, second]] = reduced
        clouds.append(barycentric)
    barycentric = np.concatenate(clouds, axis=0)
    rng = np.random.default_rng(seed + 307)
    barycentric = barycentric[rng.permutation(len(barycentric))]
    permutation_ids = np.arange(count) % len(S4_PERMUTATIONS)
    rng.shuffle(permutation_ids)
    balanced = np.empty_like(barycentric)
    for index, permutation_id in enumerate(permutation_ids):
        balanced[index] = barycentric[index, S4_PERMUTATIONS[permutation_id]]
    return balanced[:, 1:], {
        "interior_points": interior_count,
        "face_points": face_total,
        "edge_points": edge_total,
        "permutation_count_min": int(np.bincount(permutation_ids, minlength=24).min()),
        "permutation_count_max": int(np.bincount(permutation_ids, minlength=24).max()),
    }


def _compositions(total: int) -> list[tuple[int, int, int, int]]:
    return [
        (a, b, c, total - a - b - c)
        for a in range(total + 1)
        for b in range(total + 1 - a)
        for c in range(total + 1 - a - b)
    ]


def _monomial(lam: Array, powers: tuple[int, ...]) -> Array:
    value = np.ones(len(lam))
    for axis, power in enumerate(powers):
        if power:
            value *= lam[:, axis] ** power
    return value


def _monomial_derivative(lam: Array, powers: tuple[int, ...], axis: int) -> Array:
    result = np.zeros(len(lam))
    for barycentric_axis, derivative in ((0, -1.0), (axis + 1, 1.0)):
        if not powers[barycentric_axis]:
            continue
        reduced = list(powers)
        coefficient = derivative * reduced[barycentric_axis]
        reduced[barycentric_axis] -= 1
        result += coefficient * _monomial(lam, tuple(reduced))
    return result


def field_matrix_m4(
    degree: int, xyz: Array, *, include_divergences: bool = True,
    include_fields: bool = True,
) -> tuple[Array | None, Array | None]:
    """Divergences and intrinsic components of a face-tangent field basis."""
    points = np.atleast_2d(np.asarray(xyz, dtype=float))
    if not include_divergences and not include_fields:
        raise ValueError("at least one M=4 basis output must be requested")
    lam = np.column_stack((1.0 - points.sum(axis=1), points))
    if np.min(lam) < -1e-4:
        raise ValueError("M=4 Bernstein field evaluated outside the simplex")
    powers = _compositions(degree - 2)
    fields: list[Array] = []
    divergences: list[Array] = []
    for alpha in powers:
        coefficient = factorial(degree - 2)
        for power in alpha:
            coefficient /= factorial(power)
        polynomial = coefficient * _monomial(lam, alpha)
        derivatives = None
        if include_divergences:
            derivatives = [
                coefficient * _monomial_derivative(lam, alpha, axis)
                for axis in range(3)
            ]
        # Three generators suffice modulo the common barycentric gauge.
        for generator in range(3):
            field = np.empty((len(points), 3)) if include_fields else None
            divergence = np.zeros(len(points)) if include_divergences else None
            for axis in range(3):
                indicator = 1.0 if axis + 1 == generator else 0.0
                amplitude = lam[:, axis + 1] * (indicator - lam[:, generator])
                if include_fields:
                    field[:, axis] = amplitude * polynomial
                if include_divergences:
                    d_lam_generator = -1.0 if generator == 0 else (1.0 if generator == axis + 1 else 0.0)
                    d_amplitude = indicator - lam[:, generator] - lam[:, axis + 1] * d_lam_generator
                    divergence += d_amplitude * polynomial + amplitude * derivatives[axis]
            if include_fields:
                fields.append(field)
            if include_divergences:
                divergences.append(divergence)
    divergence_matrix = np.column_stack(divergences) if include_divergences else None
    vector_field_matrix = np.stack(fields, axis=2) if include_fields else None
    return divergence_matrix, vector_field_matrix

def project_s4_equivariant_coefficients(degree: int, coefficients: Array) -> Array:
    """Orthogonally average a Bernstein field over the exact S4 action."""
    powers = _compositions(degree - 2)
    lookup = {alpha: index for index, alpha in enumerate(powers)}
    source = np.asarray(coefficients, dtype=float).reshape(len(powers), 3)
    projected = np.zeros_like(source)
    for permutation in S4_PERMUTATIONS:
        inverse = np.argsort(permutation)
        for alpha_index, alpha in enumerate(powers):
            mapped_alpha = tuple(alpha[inverse[axis]] for axis in range(4))
            mapped_index = lookup[mapped_alpha]
            for generator in range(3):
                mapped_generator = permutation[generator]
                value = source[alpha_index, generator]
                if mapped_generator < 3:
                    projected[mapped_index, mapped_generator] += value
                else:
                    projected[mapped_index, :] -= value
    projected /= float(len(S4_PERMUTATIONS))
    return projected.reshape(-1)


def s4_equivariance_error(degree: int, coefficients: Array, points: Array) -> float:
    """Held-out absolute error in B(P lambda) = P B(lambda)."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    _, fields = field_matrix_m4(degree, points, include_divergences=False)
    intrinsic = np.einsum("ndc,c->nd", fields, coefficients)
    full = np.column_stack((-intrinsic.sum(axis=1), intrinsic))
    barycentric = np.column_stack((1.0 - points.sum(axis=1), points))
    worst = 0.0
    for permutation in S4_PERMUTATIONS:
        permuted_points = barycentric[:, permutation][:, 1:]
        _, permuted_fields = field_matrix_m4(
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


def torch_basis_m4(degree: int, points: torch.Tensor) -> torch.Tensor:
    if torch is None:
        raise RuntimeError("tensor Bernstein evaluation requires PyTorch")
    lam = torch.column_stack((1.0 - points.sum(dim=1), points))
    if bool(torch.any(lam < -1e-4)):
        raise ValueError("M=4 Bernstein field evaluated outside the simplex")
    lam = torch.clamp_min(lam, 0.0)
    powers = _compositions(degree - 2)
    coefficients = []
    for alpha in powers:
        coefficient = factorial(degree - 2)
        for power in alpha:
            coefficient /= factorial(power)
        coefficients.append(coefficient)
    exponents = torch.as_tensor(
        powers, dtype=points.dtype, device=points.device,
    )
    scale = torch.as_tensor(
        coefficients, dtype=points.dtype, device=points.device,
    )
    return torch.prod(lam[:, None, :].pow(exponents[None, :, :]), dim=2) * scale[None, :]


def torch_velocity_m4(degree: int, points: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    basis = torch_basis_m4(degree, points)
    field_count = basis.shape[1]
    coefficient_matrix = coefficients.reshape(field_count, 3)
    potentials = basis @ coefficient_matrix
    lam = torch.column_stack((1.0 - points.sum(dim=1), points))
    outputs = []
    for axis in range(3):
        indicator = torch.zeros(3, dtype=points.dtype, device=points.device)
        if axis + 1 < 3:
            indicator[axis + 1] = 1.0
        amplitudes = lam[:, axis + 1, None] * (indicator[None, :] - lam[:, :3])
        outputs.append(torch.sum(amplitudes * potentials, dim=1))
    return torch.stack(outputs, dim=1)

@dataclass(frozen=True)
class MoserMapM4:
    degree: int
    coefficients: Array
    density: Density
    flow_steps: int
    uniform_density: float = 6.0
    device: str = "cpu"
    batch_size: int = 8192
    tensor_density: TorchDampedCacheDensityM4 | None = None

    def apply(self, xyz: Array) -> Array:
        if torch.device(self.device).type == "cuda":
            return self._apply_torch(xyz)
        points = np.atleast_2d(np.asarray(xyz, dtype=float)).copy()
        for step in range(self.flow_steps):
            _, fields = field_matrix_m4(self.degree, points, include_divergences=False)
            velocity = np.einsum("ndc,c->nd", fields, self.coefficients)
            position = step / self.flow_steps
            path_density = (
                (1.0 - position) * self.uniform_density
                + position * np.asarray(self.density(points), dtype=float)
            )
            points = points + velocity / np.maximum(path_density[:, None], 1e-12) / self.flow_steps
            barycentric = np.column_stack((1.0 - points.sum(axis=1), points))
            if np.min(barycentric) < -1e-4:
                raise RuntimeError("M=4 Moser flow left the simplex")
        return points
    def _apply_torch(self, xyz: Array) -> Array:
        source = np.atleast_2d(np.asarray(xyz, dtype=float))
        if source.shape[1] != 3:
            raise ValueError("reference points must have shape (n, 3)")
        device = torch.device(self.device)
        coefficients = torch.as_tensor(
            self.coefficients, dtype=torch.float64, device=device,
        )
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(source), self.batch_size):
                points = torch.as_tensor(
                    source[start:start + self.batch_size], dtype=torch.float64, device=device,
                ).clone()
                for step in range(self.flow_steps):
                    velocity = torch_velocity_m4(self.degree, points, coefficients)
                    position = step / self.flow_steps
                    if self.tensor_density is None:
                        density_tensor = torch.as_tensor(
                            np.asarray(self.density(points.detach().cpu().numpy()), dtype=float),
                            dtype=torch.float64, device=device,
                        )
                    else:
                        density_tensor = self.tensor_density(points)
                    path_density = (
                        (1.0 - position) * self.uniform_density
                        + position * density_tensor
                    )
                    points = points + velocity / torch.clamp_min(
                        path_density[:, None], 1e-12,
                    ) / self.flow_steps
                    barycentric = torch.column_stack((
                        1.0 - points.sum(dim=1), points,
                    ))
                    if float(torch.min(barycentric).item()) < -1e-4:
                        raise RuntimeError("M=4 Moser flow left the simplex")
                outputs.append(points.cpu().numpy())
        return np.concatenate(outputs, axis=0)


@dataclass
class BernsteinMoserM4:
    degree: int
    collocation_points: int
    flow_steps: int
    regularization: float = 1e-10
    linear_solver: str = "regularized_normal"
    device: str = "cuda"
    batch_size: int = 8192
    collocation_scheme: str = "sobol_interior"
    enforce_s4: bool = False
    lsqr_atol: float = 1.0e-12
    lsqr_btol: float = 1.0e-12
    lsqr_iteration_limit: int | None = None

    def __post_init__(self) -> None:
        if torch is None:
            raise RuntimeError("Bernstein--Moser fitting requires PyTorch")
        if (
            self.degree < 2 or self.collocation_points < 1
            or self.flow_steps < 1 or self.regularization <= 0.0
            or self.batch_size < 1
        ):
            raise ValueError("invalid M=4 Bernstein--Moser resolution")
        if self.linear_solver not in {"regularized_normal", "column_scaled_ridge", "column_scaled_lsqr"}:
            raise ValueError("unsupported M=4 linear solver")
        if self.collocation_scheme not in {"sobol_interior", "face_enriched_s4"}:
            raise ValueError("unsupported M=4 collocation scheme")
        if self.enforce_s4 and self.collocation_scheme != "face_enriched_s4":
            raise ValueError("S4 projection requires S4-balanced face-enriched collocation")
        if self.lsqr_atol <= 0.0 or self.lsqr_btol <= 0.0:
            raise ValueError("LSQR tolerances must be positive")
        device = torch.device(self.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")


    def fit(
        self, density: Density, *, seed: int = 41001,
        initial_coefficients: Array | None = None,
    ) -> tuple[MoserMapM4, dict]:
        if self.collocation_scheme == "face_enriched_s4":
            collocation, collocation_diagnostics = face_enriched_simplex_points_m4(
                self.collocation_points, seed=seed,
            )
        else:
            collocation = simplex_points(self.collocation_points, seed=seed)
            collocation_diagnostics = {
                "interior_points": self.collocation_points,
                "face_points": 0, "edge_points": 0,
                "permutation_count_min": 0, "permutation_count_max": 0,
            }
        torch_device = torch.device(self.device)
        tensor_density = None
        if torch_device.type == "cuda":
            from surface.transport.cuda_certificate_m4 import tensorize_density_m4
            tensor_density = tensorize_density_m4(
                density, device=torch_device,
                evaluation_batch_size=min(4096, self.batch_size),
            )
        elif isinstance(density, DampedCacheDensityM4) and density.caches:
            tensor_density = TorchDampedCacheDensityM4.from_density(
                density, device=torch_device,
            )
        if tensor_density is not None:
            collocation_tensor = torch.as_tensor(
                collocation, dtype=torch.float64, device=torch_device,
            )
            with torch.inference_mode():
                target_tensor = tensor_density(collocation_tensor)
            target = target_tensor.detach().cpu().numpy()
        else:
            target = np.asarray(density(collocation), dtype=float)
            target_tensor = torch.as_tensor(
                target, dtype=torch.float64, device=torch_device,
            )
        if not np.all(np.isfinite(target)) or np.any(target <= 0.0):
            raise ValueError("M=4 density must be finite and positive")
        matrix, _ = field_matrix_m4(self.degree, collocation, include_fields=False)
        normalization_points = simplex_points(
            min(16384, max(4096, self.collocation_points // 2)),
            seed=seed + 991,
        )
        if tensor_density is None:
            normalization_target = np.asarray(density(normalization_points), dtype=float)
        else:
            with torch.inference_mode():
                normalization_target = tensor_density(torch.as_tensor(
                    normalization_points, dtype=torch.float64, device=torch_device,
                )).cpu().numpy()
        shift = float(np.mean(normalization_target) - 6.0)
        response_numpy = 6.0 - target + shift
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
            initial_scaled = None
            if initial_coefficients is not None:
                initial = np.asarray(initial_coefficients, dtype=float)
                if initial.shape != (matrix.shape[1],):
                    raise ValueError("warm-start coefficient shape does not match M=4 basis")
                initial_scaled = initial * column_scale
            iteration_limit = self.lsqr_iteration_limit or 8 * matrix.shape[1]
            solution = lsqr(
                augmented, augmented_rhs, atol=self.lsqr_atol, btol=self.lsqr_btol,
                iter_lim=iteration_limit, x0=initial_scaled, show=False,
            )
            coefficients = solution[0] / column_scale
            solve_diagnostics = {
                "lsqr_stop_code": int(solution[1]),
                "lsqr_iterations": int(solution[2]),
                "lsqr_residual_norm": float(solution[3]),
                "lsqr_normal_residual_norm": float(solution[4]),
                "lsqr_condition_estimate": float(solution[6]),
                "warm_start_used": initial_scaled is not None,
            }
        else:
            design = torch.as_tensor(matrix, dtype=torch.float64, device=torch_device)
            response = torch.as_tensor(
                response_numpy, dtype=torch.float64, device=torch_device,
            )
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
            solve_diagnostics = {"warm_start_used": False}
        if self.enforce_s4:
            coefficients = project_s4_equivariant_coefficients(
                self.degree, coefficients,
            )
        fitted = MoserMapM4(
            degree=self.degree,
            coefficients=coefficients,
            density=density,
            flow_steps=self.flow_steps,
            device=self.device,
            batch_size=self.batch_size,
            tensor_density=tensor_density,
        )
        heldout = simplex_points(min(8192, self.collocation_points), seed=seed + 1)
        held_matrix, _ = field_matrix_m4(self.degree, heldout, include_fields=False)
        if tensor_density is None:
            held_target = np.asarray(density(heldout))
        else:
            with torch.inference_mode():
                held_target = tensor_density(torch.as_tensor(
                    heldout, dtype=torch.float64, device=torch_device,
                )).cpu().numpy()
        held_rhs = 6.0 - held_target + shift
        equivariance_points = simplex_points(
            min(512, self.collocation_points), seed=seed + 2,
        )
        diagnostics = {
            "compatibility_shift": shift,
            "linear_solver": self.linear_solver,
            "collocation_scheme": self.collocation_scheme,
            "s4_projection_enabled": self.enforce_s4,
            "heldout_divergence_error": float(np.max(np.abs(held_matrix @ coefficients - held_rhs))),
            "heldout_s4_equivariance_error": s4_equivariance_error(
                self.degree, coefficients, equivariance_points,
            ),
            **collocation_diagnostics,
            **solve_diagnostics,
        }
        return fitted, diagnostics


def pullback_cell_masses_m4(map_: MoserMapM4, mesh, density: Density, *, samples: int, seed: int) -> Array:
    """Independently integrate target mass using numerical pullback Jacobians."""
    local = simplex_points(samples, seed=seed)
    local_barycentric = np.column_stack((1.0 - local.sum(axis=1), local))
    cells = mesh.uvw[mesh.tetrahedra]
    points = np.einsum("sa,cad->csd", local_barycentric, cells).reshape(-1, 3)
    mapped = map_.apply(points)
    epsilon = 2e-6
    jacobian = np.empty((len(points), 3, 3))
    for axis in range(3):
        perturbation = np.zeros_like(points)
        perturbation[:, axis] = epsilon
        jacobian[:, :, axis] = (
            map_.apply(points + perturbation) - map_.apply(points - perturbation)
        ) / (2.0 * epsilon)
    integrand = np.asarray(density(mapped)) * np.abs(np.linalg.det(jacobian))
    reference_volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])) / 6.0
    return reference_volumes * integrand.reshape(len(cells), samples).mean(axis=1)


def flat_cell_mass_metrics_m4(
    transported: Array, mesh, density: Density, *, samples: int, seed: int,
) -> dict:
    local = simplex_points(samples, seed=seed)
    local_barycentric = np.column_stack((1.0 - local.sum(axis=1), local))
    cells = np.asarray(transported, dtype=float)[mesh.tetrahedra]
    points = np.einsum("sa,cad->csd", local_barycentric, cells).reshape(-1, 3)
    volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])) / 6.0
    masses = volumes * np.asarray(density(points)).reshape(len(cells), samples).mean(axis=1)
    scaled = masses / masses.mean()
    return {
        "flat_mass_residual": float(np.max(np.abs(scaled - 1.0))),
        "flat_mass_cv": float(np.std(masses) / np.mean(masses)),
    }


def certify_m4(
    map_: MoserMapM4, mesh, density: Density, *, samples: tuple[int, int],
    seed: int, backend: str = "auto",
) -> dict:
    """Certify M=4 transport, using batched CUDA by default for CUDA maps.

    ``backend='cpu'`` preserves the registered NumPy audit implementation.
    Unsupported CUDA densities fail closed rather than silently transferring
    density evaluations through the host.
    """
    if backend not in {"auto", "cuda", "cpu"}:
        raise ValueError("M=4 certificate backend must be auto, cuda, or cpu")
    map_device = str(getattr(map_, "device", "cpu"))
    use_cuda = backend == "cuda" or (
        backend == "auto" and torch is not None
        and torch.device(map_device).type == "cuda"
    )
    if use_cuda:
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA M=4 certificate requested without available CUDA")
        from surface.transport.cuda_certificate_m4 import (
            BatchedTorchMoserMapM4,
            certify_m4_cuda,
            identity_tensor_map_m4,
            tensorize_density_m4,
        )
        torch_device = torch.device(map_device if map_device != "cpu" else "cuda")
        tensor_density = tensorize_density_m4(density, device=torch_device)
        if hasattr(map_, "coefficients"):
            tensor_map = BatchedTorchMoserMapM4.from_registered(
                map_, tensor_density, device=str(torch_device),
                batch_size=int(getattr(map_, "batch_size", 65536)),
            )
        else:
            tensor_map = identity_tensor_map_m4
        result = certify_m4_cuda(
            tensor_map, mesh, tensor_density, samples=samples,
            seed=seed, device=str(torch_device),
        )
        result["certificate_backend"] = "fully_batched_cuda_float64"
        return result

    transported = map_.apply(mesh.uvw)
    transported[mesh.corner_indices] = mesh.uvw[mesh.corner_indices]
    orientation, condition = tetrahedron_quality(transported, mesh.tetrahedra, mesh.uvw)
    low = pullback_cell_masses_m4(map_, mesh, density, samples=samples[0], seed=seed)
    high = pullback_cell_masses_m4(map_, mesh, density, samples=samples[1], seed=seed + 1)
    low_scaled, high_scaled = low / low.mean(), high / high.mean()
    flat = flat_cell_mass_metrics_m4(
        transported, mesh, density, samples=samples[1], seed=seed + 1701,
    )
    return {
        "minimum_orientation_ratio": orientation,
        "maximum_cell_condition": condition,
        "maximum_face_drift": simplex_face_drift_m4(mesh, transported),
        "independent_mass_residual_low": float(np.max(np.abs(low_scaled - 1.0))),
        "independent_mass_residual_high": float(np.max(np.abs(high_scaled - 1.0))),
        "mass_refinement_disagreement": float(np.max(np.abs(low_scaled - high_scaled))),
        "certificate_backend": "cpu_numpy_audit",
        **flat,
    }
