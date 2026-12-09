"""Torch backend for the M=3 face-preserving Bernstein--Moser transport.

The implementation mirrors bernstein_moser.py in float64, while keeping the
collocation matrix, P1 density caches, least-squares solve, and Euler flow on a
Torch device. It can run on CPU for parity tests and on CUDA for experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Callable

import numpy as np
import torch

from surface.geometry.simplex import TriangleMesh, triangle_quality, triangular_lattice
from surface.transport.bernstein_moser import _points
from surface.transport.certificates import TransportCertificate
from surface.transport.density import DampedCacheDensityM3, PiecewiseLinearDensityM3

Array = np.ndarray
Density = Callable[[Array], Array]
Tensor = torch.Tensor


def _powers(degree: int) -> list[tuple[int, int, int]]:
    return [
        (a, b, degree - a - b)
        for a in range(degree + 1)
        for b in range(degree + 1 - a)
    ]


def _barycentric(points: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    lam0 = 1.0 - points[:, 0] - points[:, 1]
    lam1, lam2 = points[:, 0], points[:, 1]
    if bool(torch.any(lam0 < -1e-12) or torch.any(lam1 < -1e-12) or torch.any(lam2 < -1e-12)):
        raise ValueError("Bernstein field evaluated outside the reference simplex")
    return torch.clamp_min(lam0, 0.0), torch.clamp_min(lam1, 0.0), torch.clamp_min(lam2, 0.0)


def _monomial(lam0: Tensor, lam1: Tensor, lam2: Tensor, a: int, b: int, c: int) -> Tensor:
    return lam0.pow(a) * lam1.pow(b) * lam2.pow(c)


def _derivative(
    lam0: Tensor, lam1: Tensor, lam2: Tensor,
    a: int, b: int, c: int, axis: int,
) -> Tensor:
    result = torch.zeros_like(lam0)
    if a:
        result = result - a * _monomial(lam0, lam1, lam2, a - 1, b, c)
    if axis == 0 and b:
        result = result + b * _monomial(lam0, lam1, lam2, a, b - 1, c)
    if axis == 1 and c:
        result = result + c * _monomial(lam0, lam1, lam2, a, b, c - 1)
    return result


def divergence_matrix(degree: int, points: Tensor) -> Tensor:
    """Return the Torch equivalent of the CPU face-tangent divergence matrix."""
    lam0, lam1, lam2 = _barycentric(points)
    divergence0: list[Tensor] = []
    divergence1: list[Tensor] = []
    for a, b, c in _powers(degree - 2):
        coefficient = factorial(degree - 2) / (
            factorial(a) * factorial(b) * factorial(c)
        )
        divergence0.append(-coefficient * (
            _derivative(lam0, lam1, lam2, a + 1, b + 1, c, 0)
            + _derivative(lam0, lam1, lam2, a + 1, b, c + 1, 1)
        ))
        divergence1.append(coefficient * (
            _derivative(lam0, lam1, lam2, a + 1, b + 1, c, 0)
            + _derivative(lam0, lam1, lam2, a, b + 1, c + 1, 0)
            - _derivative(lam0, lam1, lam2, a, b + 1, c + 1, 1)
        ))
    return torch.stack((*divergence0, *divergence1), dim=1)


def velocity(degree: int, points: Tensor, coefficients: Tensor) -> Tensor:
    """Contract the Bernstein fields without materializing an n-by-2-by-c tensor."""
    lam0, lam1, lam2 = _barycentric(points)
    basis = []
    for a, b, c in _powers(degree - 2):
        coefficient = factorial(degree - 2) / (
            factorial(a) * factorial(b) * factorial(c)
        )
        basis.append(coefficient * _monomial(lam0, lam1, lam2, a, b, c))
    matrix = torch.stack(basis, dim=1)
    field_count = matrix.shape[1]
    p0 = matrix @ coefficients[:field_count]
    p1 = matrix @ coefficients[field_count:]
    return torch.column_stack((
        -lam0 * lam1 * p0 + lam1 * (lam0 + lam2) * p1,
        -lam0 * lam2 * p0 - lam1 * lam2 * p1,
    ))


def _lattice_index(level: int, i: Tensor, j: Tensor) -> Tensor:
    return i * (level + 1) - i * (i - 1) // 2 + j


@dataclass(frozen=True)
class TorchPiecewiseLinearDensityM3:
    """Vectorized Torch view of a normalized triangular P1 cache."""

    level: int
    values: Tensor

    @classmethod
    def from_cpu(
        cls, density: PiecewiseLinearDensityM3, *, device: torch.device, dtype: torch.dtype,
    ) -> "TorchPiecewiseLinearDensityM3":
        return cls(
            density.level,
            torch.as_tensor(density.values, dtype=dtype, device=device),
        )

    def __call__(self, points: Tensor) -> Tensor:
        lam0, _, _ = _barycentric(points)
        del lam0
        level = self.level
        x = torch.clamp(points[:, 0] * level, 0.0, float(level))
        y = torch.clamp(points[:, 1] * level, 0.0, float(level))
        i = torch.clamp(torch.floor(x).to(torch.int64), max=level - 1)
        j = torch.clamp(torch.floor(y).to(torch.int64), max=level - 1)
        boundary = i + j >= level
        decrement_i = boundary & (i > 0)
        i = i - decrement_i.to(torch.int64)
        j = j - (boundary & ~decrement_i).to(torch.int64)
        local_u, local_v = x - i, y - j

        a = _lattice_index(level, i, j)
        b = _lattice_index(level, i + 1, j)
        c = _lattice_index(level, i, j + 1)
        lower = (
            (1.0 - local_u - local_v) * self.values[a]
            + local_u * self.values[b]
            + local_v * self.values[c]
        )

        upper_mask = (local_u + local_v > 1.0 + 1e-12) & (i + j != level - 1)
        d_i = torch.where(upper_mask, i + 1, torch.zeros_like(i))
        d_j = torch.where(upper_mask, j + 1, torch.zeros_like(j))
        d = _lattice_index(level, d_i, d_j)
        upper = (
            (1.0 - local_v) * self.values[b]
            + (local_u + local_v - 1.0) * self.values[d]
            + (1.0 - local_u) * self.values[c]
        )
        return torch.where(upper_mask, upper, lower)


class TorchDensityM3:
    """On-device evaluator for production P1/damped densities with CPU fallback."""

    def __init__(
        self, density: Density, *, device: torch.device, dtype: torch.dtype,
    ) -> None:
        self.cpu_density = density
        self.device = device
        self.dtype = dtype
        self.alpha: float | None = None
        self.caches: tuple[TorchPiecewiseLinearDensityM3, ...] = ()
        if isinstance(density, DampedCacheDensityM3):
            self.alpha = density.alpha
            self.caches = tuple(
                TorchPiecewiseLinearDensityM3.from_cpu(
                    cache, device=device, dtype=dtype,
                )
                for cache in density.caches
            )
        elif isinstance(density, PiecewiseLinearDensityM3):
            self.alpha = 1.0
            self.caches = (
                TorchPiecewiseLinearDensityM3.from_cpu(
                    density, device=device, dtype=dtype,
                ),
            )

    def __call__(self, points: Tensor) -> Tensor:
        if self.caches:
            if isinstance(self.cpu_density, DampedCacheDensityM3):
                result = torch.full(
                    (len(points),), 2.0, dtype=self.dtype, device=self.device,
                )
                assert self.alpha is not None
                for cache in self.caches:
                    result = (1.0 - self.alpha) * result + self.alpha * cache(points)
                return result
            return self.caches[0](points)

        # Analytic oracle densities are already vectorized. This fallback
        # transfers only an n-vector back to the device and preserves semantics.
        cpu_points = points.detach().cpu().numpy()
        values = np.asarray(self.cpu_density(cpu_points), dtype=float)
        return torch.as_tensor(values, dtype=self.dtype, device=self.device)


@dataclass(frozen=True)
class TorchMoserMapM3:
    """Continuous Moser map evaluated with Torch on CPU or CUDA."""

    degree: int
    coefficients: Array
    density: Density
    uniform_density: float
    flow_steps: int
    device: str
    batch_size: int = 65536

    def apply(self, uv: Array, *, triangles: Array | None = None) -> Array:
        source = np.atleast_2d(np.asarray(uv, dtype=float))
        if source.shape[1] != 2:
            raise ValueError("reference points must have shape (n, 2)")
        torch_device = torch.device(self.device)
        density = TorchDensityM3(
            self.density, device=torch_device, dtype=torch.float64,
        )
        coefficients = torch.as_tensor(
            self.coefficients, dtype=torch.float64, device=torch_device,
        )
        chunk_size = len(source) if triangles is not None else self.batch_size
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(source), chunk_size):
                points = torch.as_tensor(
                    source[start:start + chunk_size],
                    dtype=torch.float64,
                    device=torch_device,
                ).clone()
                for step in range(self.flow_steps):
                    field = velocity(self.degree, points, coefficients)
                    path_position = step / self.flow_steps
                    path_density = (
                        (1.0 - path_position) * self.uniform_density
                        + path_position * density(points)
                    )
                    candidate = points + field / torch.clamp_min(
                        path_density[:, None], 1e-12,
                    ) / self.flow_steps
                    barycentric = torch.column_stack((
                        1.0 - candidate.sum(dim=1), candidate,
                    ))
                    if float(torch.min(barycentric).item()) < -1e-12:
                        raise RuntimeError(
                            "Moser Euler step left the simplex; refine transport resolution"
                        )
                    points = candidate
                outputs.append(points.cpu().numpy())
        transported = np.concatenate(outputs, axis=0)
        if triangles is not None:
            orientation, _ = triangle_quality(transported, triangles)
            if orientation <= 0.0:
                raise RuntimeError(
                    "Moser Euler step inverted a mesh cell; refine transport resolution"
                )
        return transported

    __call__ = apply


@dataclass
class TorchBernsteinMoser:
    """Drop-in Torch transport backend with CPU/CUDA device selection."""

    degree: int = 10
    collocation_points: int = 65536
    flow_steps: int = 96
    regularization: float = 1e-10
    certificate_subdivisions: int = 4
    device: str = "cuda"
    batch_size: int = 65536

    def __post_init__(self) -> None:
        if self.degree < 2:
            raise ValueError("face-tangent Bernstein fields require degree at least two")
        if (
            self.collocation_points < 1
            or self.flow_steps < 1
            or self.regularization <= 0.0
            or self.certificate_subdivisions < 1
            or self.batch_size < 1
        ):
            raise ValueError("invalid Torch Bernstein--Moser resolution")
        device = torch.device(self.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    def fitted_map(
        self, density: Density, uniform_density: float = 2.0,
    ) -> tuple[TorchMoserMapM3, float, float]:
        device = torch.device(self.device)
        dtype = torch.float64
        torch_density = TorchDensityM3(density, device=device, dtype=dtype)
        collocation = torch.as_tensor(
            _points(self.collocation_points), dtype=dtype, device=device,
        )
        target = torch_density(collocation)
        if not bool(torch.all(torch.isfinite(target)) and torch.all(target > 0.0)):
            raise ValueError("transport density must be finite and strictly positive")
        shift_tensor = torch.mean(target - uniform_density)
        matrix = divergence_matrix(self.degree, collocation)
        rhs = uniform_density - target + shift_tensor
        regularizer = torch.sqrt(torch.tensor(
            self.regularization, dtype=dtype, device=device,
        ))
        augmented_matrix = torch.vstack((
            matrix,
            regularizer * torch.eye(matrix.shape[1], dtype=dtype, device=device),
        ))
        augmented_rhs = torch.cat((
            rhs,
            torch.zeros(matrix.shape[1], dtype=dtype, device=device),
        ))
        coefficients = torch.linalg.lstsq(
            augmented_matrix, augmented_rhs,
        ).solution

        heldout = torch.as_tensor(
            _points(
                min(8192, self.collocation_points),
                start=self.collocation_points + 7919,
            ),
            dtype=dtype,
            device=device,
        )
        heldout_rhs = (
            uniform_density - torch_density(heldout) + shift_tensor
        )
        heldout_error = torch.max(torch.abs(
            divergence_matrix(self.degree, heldout) @ coefficients - heldout_rhs
        ))
        map_ = TorchMoserMapM3(
            degree=self.degree,
            coefficients=coefficients.detach().cpu().numpy(),
            density=density,
            uniform_density=uniform_density,
            flow_steps=self.flow_steps,
            device=self.device,
            batch_size=self.batch_size,
        )
        return map_, float(shift_tensor.item()), float(heldout_error.item())

    def transport_with_map(
        self, mesh: TriangleMesh, density: Density, uniform_density: float = 2.0,
    ) -> tuple[Array, TransportCertificate, TorchMoserMapM3]:
        from surface.transport.bernstein_moser import _curved_cell_mass_defect

        map_, shift, heldout_error = self.fitted_map(density, uniform_density)
        points = map_.apply(mesh.uv, triangles=mesh.triangles)
        mass_defect = _curved_cell_mass_defect(
            map_, mesh, density, uniform_density, self.certificate_subdivisions,
        )
        orientation, condition = triangle_quality(points, mesh.triangles)
        start = mesh.barycentric
        end = np.column_stack((1.0 - points.sum(axis=1), points))
        face_drift = float(np.max(np.abs(end[np.isclose(start, 0.0)])))
        certificate = TransportCertificate(
            shift, heldout_error, mass_defect, orientation, condition, face_drift,
        )
        return points, certificate, map_

    def transport(
        self, mesh: TriangleMesh, density: Density, uniform_density: float = 2.0,
    ) -> tuple[Array, TransportCertificate]:
        points, certificate, _ = self.transport_with_map(
            mesh, density, uniform_density,
        )
        return points, certificate

