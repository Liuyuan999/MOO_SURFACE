"""Fully batched float64 CUDA certificate for M=4 Moser transports.

This module deliberately does not replace the registered CPU certificate.  It
implements the same quadrature, central-difference pullback Jacobian, geometry,
and flat-cell diagnostics with all density, flow, determinant, and reduction
work resident on one torch device.  It is therefore suitable for agreement
tests before it is wired into long-running campaigns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from surface.geometry.reconstruction_nd import (
    M4_PERMUTATIONS, RadialS4WendlandP2M4,
)
from surface.transport.bernstein_moser_m4 import MoserMapM4, simplex_points, torch_velocity_m4
from surface.transport.density_m4 import (
    ContinuousReconstructionDensityM4,
    DampedCacheDensityM4,
    TorchDampedCacheDensityM4,
)

TensorDensity = Callable[[torch.Tensor], torch.Tensor]
TensorMap = Callable[[torch.Tensor], torch.Tensor]


def _torch_kernel(radius: torch.Tensor) -> torch.Tensor:
    clipped = torch.clamp(radius, 0.0, 1.0)
    return (1.0 - clipped).pow(8) * (
        32.0 * clipped.pow(3) + 25.0 * clipped.square() + 8.0 * clipped + 1.0
    )


def _torch_polynomial_p2(points: torch.Tensor) -> torch.Tensor:
    columns = [torch.ones(len(points), dtype=points.dtype, device=points.device)]
    columns.extend(points[:, axis] for axis in range(points.shape[1]))
    columns.extend(
        points[:, first] * points[:, second]
        for first in range(points.shape[1])
        for second in range(first, points.shape[1])
    )
    return torch.column_stack(columns)


@dataclass(frozen=True)
class TorchLocalWendlandP2ND:
    """Padded tensor form of the registered local Wendland/P2 reconstruction."""

    centers: torch.Tensor
    patch_nodes: torch.Tensor
    patch_node_mask: torch.Tensor
    coefficients: torch.Tensor
    rbf_radii: torch.Tensor
    patch_radii: torch.Tensor
    value_dimension: int
    evaluation_batch_size: int = 2048

    @classmethod
    def from_reconstruction(
        cls, reconstruction, *, device: torch.device,
        evaluation_batch_size: int = 2048,
    ) -> "TorchLocalWendlandP2ND":
        patches = reconstruction._patches
        maximum_nodes = max(len(patch[0]) for patch in patches)
        polynomial_size = int(reconstruction.polynomial_size)
        value_dimension = int(reconstruction.values.shape[1])
        patch_nodes = np.zeros((len(patches), maximum_nodes, reconstruction.dimension))
        patch_node_mask = np.zeros((len(patches), maximum_nodes), dtype=bool)
        coefficients = np.zeros((
            len(patches), maximum_nodes + polynomial_size, value_dimension,
        ))
        rbf_radii = np.empty(len(patches))
        patch_radii = np.empty(len(patches))
        for index, patch in enumerate(patches):
            nodes, local_coefficients, rbf_radius, patch_radius = patch
            count = len(nodes)
            patch_nodes[index, :count] = nodes
            patch_node_mask[index, :count] = True
            coefficients[index, :count] = local_coefficients[:count]
            coefficients[index, maximum_nodes:] = local_coefficients[count:]
            rbf_radii[index] = rbf_radius
            patch_radii[index] = patch_radius
        return cls(
            centers=torch.as_tensor(reconstruction.nodes, dtype=torch.float64, device=device),
            patch_nodes=torch.as_tensor(patch_nodes, dtype=torch.float64, device=device),
            patch_node_mask=torch.as_tensor(patch_node_mask, dtype=torch.bool, device=device),
            coefficients=torch.as_tensor(coefficients, dtype=torch.float64, device=device),
            rbf_radii=torch.as_tensor(rbf_radii, dtype=torch.float64, device=device),
            patch_radii=torch.as_tensor(patch_radii, dtype=torch.float64, device=device),
            value_dimension=value_dimension,
            evaluation_batch_size=evaluation_batch_size,
        )

    def _evaluate_batch(self, points: torch.Tensor) -> torch.Tensor:
        center_distance = torch.linalg.vector_norm(
            points[:, None, :] - self.centers[None, :, :], dim=2,
        )
        active = center_distance < self.patch_radii[None, :]
        blending = _torch_kernel(center_distance / self.patch_radii[None, :]) * active
        node_distance = torch.linalg.vector_norm(
            points[:, None, None, :] - self.patch_nodes[None, :, :, :], dim=3,
        )
        kernel = _torch_kernel(node_distance / self.rbf_radii[None, :, None])
        kernel = kernel * self.patch_node_mask[None, :, :]
        polynomial = _torch_polynomial_p2(points)
        design = torch.cat((
            kernel,
            polynomial[:, None, :].expand(-1, len(self.centers), -1),
        ), dim=2)
        local_values = torch.einsum("npl,plo->npo", design, self.coefficients)
        normalization = blending.sum(dim=1)
        output = torch.einsum("np,npo->no", blending, local_values)
        missing = normalization <= 0.0
        if bool(torch.any(missing)):
            missing_points = points[missing]
            nearest = torch.argmin(torch.linalg.vector_norm(
                missing_points[:, None, :] - self.centers[None, :, :], dim=2,
            ), dim=1)
            selected_nodes = self.patch_nodes[nearest]
            selected_mask = self.patch_node_mask[nearest]
            selected_kernel = _torch_kernel(torch.linalg.vector_norm(
                missing_points[:, None, :] - selected_nodes, dim=2,
            ) / self.rbf_radii[nearest, None]) * selected_mask
            selected_design = torch.cat((
                selected_kernel, _torch_polynomial_p2(missing_points),
            ), dim=1)
            output[missing] = torch.einsum(
                "nl,nlo->no", selected_design, self.coefficients[nearest],
            )
            normalization = torch.where(
                missing, torch.ones_like(normalization), normalization,
            )
        return output / normalization[:, None]

    def evaluate(self, points: torch.Tensor) -> torch.Tensor:
        outputs = [
            self._evaluate_batch(points[start:start + self.evaluation_batch_size])
            for start in range(0, len(points), self.evaluation_batch_size)
        ]
        return torch.cat(outputs, dim=0)

    def area_factor(self, points: torch.Tensor, step: float) -> torch.Tensor:
        perturbed = []
        for axis in range(points.shape[1]):
            offset = torch.zeros_like(points)
            offset[:, axis] = step
            perturbed.extend((points + offset, points - offset))
        values = self.evaluate(torch.cat(perturbed, dim=0))
        count = len(points)
        jacobian = torch.empty(
            (count, self.value_dimension, points.shape[1]),
            dtype=points.dtype, device=points.device,
        )
        for axis in range(points.shape[1]):
            plus = values[2 * axis * count:(2 * axis + 1) * count]
            minus = values[(2 * axis + 1) * count:(2 * axis + 2) * count]
            jacobian[:, :, axis] = (plus - minus) / (2.0 * step)
        gram = torch.einsum("noi,noj->nij", jacobian, jacobian)
        return torch.sqrt(torch.clamp_min(torch.linalg.det(gram), 0.0)) / np.sqrt(
            float(self.value_dimension)
        )


@dataclass(frozen=True)
class TorchRadialS4WendlandP2M4:
    scalar: TorchLocalWendlandP2ND
    delta: float
    permutations: torch.Tensor
    value_dimension: int = 4

    @classmethod
    def from_reconstruction(
        cls, reconstruction: RadialS4WendlandP2M4, *, device: torch.device,
        evaluation_batch_size: int = 2048,
    ) -> "TorchRadialS4WendlandP2M4":
        scalar = TorchLocalWendlandP2ND.from_reconstruction(
            reconstruction.scalar, device=device,
            evaluation_batch_size=evaluation_batch_size,
        )
        permutation_array = np.stack(M4_PERMUTATIONS)
        return cls(
            scalar, float(reconstruction.delta),
            torch.as_tensor(permutation_array, dtype=torch.long, device=device),
        )

    def evaluate(self, points: torch.Tensor) -> torch.Tensor:
        points = torch.atleast_2d(points)
        barycentric = torch.column_stack((1.0 - points.sum(dim=1), points))
        orbit = barycentric[:, self.permutations][:, :, 1:].reshape(-1, 3)
        scale = self.scalar.evaluate(orbit)[:, 0].reshape(len(points), 24).mean(dim=1)
        weights = self.delta + (1.0 - 4.0 * self.delta) * barycentric
        return scale[:, None] * weights

    def area_factor(self, points: torch.Tensor, step: float) -> torch.Tensor:
        perturbed = []
        for axis in range(points.shape[1]):
            offset = torch.zeros_like(points)
            offset[:, axis] = step
            perturbed.extend((points + offset, points - offset))
        values = self.evaluate(torch.cat(perturbed, dim=0))
        count = len(points)
        jacobian = torch.empty(
            (count, 4, 3), dtype=points.dtype, device=points.device,
        )
        for axis in range(3):
            plus = values[2 * axis * count:(2 * axis + 1) * count]
            minus = values[(2 * axis + 1) * count:(2 * axis + 2) * count]
            jacobian[:, :, axis] = (plus - minus) / (2.0 * step)
        gram = torch.einsum("noi,noj->nij", jacobian, jacobian)
        return torch.sqrt(torch.clamp_min(torch.linalg.det(gram), 0.0)) / 2.0


@dataclass(frozen=True)
class TorchContinuousReconstructionDensityM4:
    reconstructions: tuple[TorchLocalWendlandP2ND, ...]
    normalizers: torch.Tensor
    alpha: float
    finite_difference_step: float
    floor: float

    @classmethod
    def from_density(
        cls, density: ContinuousReconstructionDensityM4, *, device: torch.device,
        evaluation_batch_size: int = 2048,
    ) -> "TorchContinuousReconstructionDensityM4":
        return cls(
            reconstructions=tuple(
                (
                    TorchRadialS4WendlandP2M4.from_reconstruction(
                        reconstruction, device=device,
                        evaluation_batch_size=evaluation_batch_size,
                    )
                    if isinstance(reconstruction, RadialS4WendlandP2M4)
                    else TorchLocalWendlandP2ND.from_reconstruction(
                        reconstruction, device=device,
                        evaluation_batch_size=evaluation_batch_size,
                    )
                )
                for reconstruction in density.reconstructions
            ),
            normalizers=torch.as_tensor(
                density.normalizers, dtype=torch.float64, device=device,
            ),
            alpha=float(density.alpha),
            finite_difference_step=float(density.finite_difference_step),
            floor=float(density.floor),
        )

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        result = torch.full(
            (len(points),), 6.0, dtype=points.dtype, device=points.device,
        )
        for reconstruction, normalizer in zip(self.reconstructions, self.normalizers):
            raw = reconstruction.area_factor(points, self.finite_difference_step)
            target = torch.clamp_min(raw, self.floor) / normalizer
            result = (1.0 - self.alpha) * result + self.alpha * target
        return result


@dataclass(frozen=True)
class TorchAnalyticDensityM4:
    """Torch evaluator matching ``run_transport_m4.AnalyticDensityM4``."""

    kind: str
    normalizer: float
    delta: float = 0.01
    kappa: float = 0.0

    def __call__(self, xyz: torch.Tensor) -> torch.Tensor:
        points = torch.atleast_2d(xyz)
        barycentric = torch.column_stack((1.0 - points.sum(dim=1), points))
        weights = self.delta + (1.0 - 4.0 * self.delta) * barycentric
        if self.kind == "uniform":
            raw = torch.ones(len(points), dtype=points.dtype, device=points.device)
            return raw / self.normalizer

        identity = torch.eye(4, dtype=points.dtype, device=points.device)
        coordinate = (1.0 - 4.0 * self.delta) * torch.tensor(
            ((-1.0, -1.0, -1.0),
             (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0),
             (0.0, 0.0, 1.0)),
            dtype=points.dtype, device=points.device,
        )
        if self.kind == "dtlz2":
            norm = torch.linalg.vector_norm(weights, dim=1)
            image = weights / norm[:, None]
            derivative = (
                identity[None] - image[:, :, None] * image[:, None, :]
            ) / norm[:, None, None]
        elif self.kind == "radial":
            center = torch.full((4,), 0.25, dtype=points.dtype, device=points.device)
            scale = torch.exp(self.kappa * torch.sum((weights - center).square(), dim=1))
            derivative = scale[:, None, None] * (
                identity[None]
                + weights[:, :, None]
                * (2.0 * self.kappa * (weights - center))[:, None, :]
            )
        else:
            raise ValueError(f"unknown analytic M=4 density {self.kind}")
        jacobian = torch.einsum("nom,mi->noi", derivative, coordinate)
        gram = torch.einsum("noi,noj->nij", jacobian, jacobian)
        raw = torch.sqrt(torch.clamp_min(torch.linalg.det(gram), 0.0))
        return raw / self.normalizer




@dataclass(frozen=True)
class TorchUniformDensityM4:
    value: float = 6.0

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (len(points),), self.value,
            dtype=points.dtype, device=points.device,
        )


def tensorize_density_m4(
    density, *, device: torch.device,
    evaluation_batch_size: int = 2048,
) -> TensorDensity:
    """Convert supported registered M=4 densities without a CPU fallback."""
    if isinstance(density, ContinuousReconstructionDensityM4):
        return TorchContinuousReconstructionDensityM4.from_density(
            density, device=device,
            evaluation_batch_size=evaluation_batch_size,
        )
    if isinstance(density, DampedCacheDensityM4):
        if not density.caches:
            return TorchUniformDensityM4()
        return TorchDampedCacheDensityM4.from_density(density, device=device)
    required = ("kind", "normalizer", "delta", "kappa")
    if all(hasattr(density, name) for name in required):
        return TorchAnalyticDensityM4(
            kind=str(density.kind), normalizer=float(density.normalizer),
            delta=float(density.delta), kappa=float(density.kappa),
        )
    raise TypeError(
        f"no tensor-native M=4 density adapter for {type(density).__name__}; "
        "request backend='cpu' explicitly for an audit"
    )
@dataclass(frozen=True)
class BatchedTorchMoserMapM4:
    """Device-resident Euler flow matching the registered M=4 map."""

    degree: int
    coefficients: np.ndarray
    density: TensorDensity
    flow_steps: int
    device: str = "cuda"
    batch_size: int = 65536
    uniform_density: float = 6.0

    @classmethod
    def from_registered(
        cls,
        map_: MoserMapM4,
        density: TensorDensity,
        *,
        device: str = "cuda",
        batch_size: int = 65536,
    ) -> "BatchedTorchMoserMapM4":
        return cls(
            degree=int(map_.degree),
            coefficients=np.asarray(map_.coefficients, dtype=float),
            density=density,
            flow_steps=int(map_.flow_steps),
            device=device,
            batch_size=batch_size,
            uniform_density=float(map_.uniform_density),
        )

    def __call__(self, xyz: torch.Tensor) -> torch.Tensor:
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("reference points must have shape (n, 3)")
        device = torch.device(self.device)
        source = xyz.to(device=device, dtype=torch.float64)
        coefficients = torch.as_tensor(
            self.coefficients, dtype=torch.float64, device=device,
        )
        outputs: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(source), self.batch_size):
                points = source[start:start + self.batch_size].clone()
                for step in range(self.flow_steps):
                    velocity = torch_velocity_m4(self.degree, points, coefficients)
                    position = step / self.flow_steps
                    target_density = self.density(points)
                    path_density = (
                        (1.0 - position) * self.uniform_density
                        + position * target_density
                    )
                    points = points + velocity / torch.clamp_min(
                        path_density[:, None], 1.0e-12,
                    ) / self.flow_steps
                    barycentric = torch.column_stack((1.0 - points.sum(dim=1), points))
                    if bool(torch.any(barycentric < -1.0e-4)):
                        raise RuntimeError("M=4 Moser flow left the simplex")
                outputs.append(points)
        return torch.cat(outputs, dim=0)


def identity_tensor_map_m4(xyz: torch.Tensor) -> torch.Tensor:
    return xyz.clone()


def _sample_cells(mesh, samples: int, seed: int, device: torch.device):
    local = simplex_points(samples, seed=seed)
    local_barycentric = np.column_stack((1.0 - local.sum(axis=1), local))
    barycentric = torch.as_tensor(local_barycentric, dtype=torch.float64, device=device)
    cells = torch.as_tensor(
        mesh.uvw[mesh.tetrahedra], dtype=torch.float64, device=device,
    )
    points = torch.einsum("sa,cad->csd", barycentric, cells).reshape(-1, 3)
    return cells, points


def pullback_cell_masses_m4_cuda(
    map_tensor: TensorMap,
    mesh,
    density: TensorDensity,
    *,
    samples: int,
    seed: int,
    device: str = "cuda",
    epsilon: float = 2.0e-6,
) -> torch.Tensor:
    """Evaluate every base and +/- finite-difference flow in one batched call."""
    torch_device = torch.device(device)
    cells, points = _sample_cells(mesh, samples, seed, torch_device)
    perturbations = []
    for axis in range(3):
        offset = torch.zeros_like(points)
        offset[:, axis] = epsilon
        perturbations.extend((points + offset, points - offset))
    all_points = torch.cat((points, *perturbations), dim=0)
    all_mapped = map_tensor(all_points)
    count = len(points)
    mapped = all_mapped[:count]
    jacobian = torch.empty((count, 3, 3), dtype=torch.float64, device=torch_device)
    for axis in range(3):
        plus = all_mapped[(1 + 2 * axis) * count:(2 + 2 * axis) * count]
        minus = all_mapped[(2 + 2 * axis) * count:(3 + 2 * axis) * count]
        jacobian[:, :, axis] = (plus - minus) / (2.0 * epsilon)
    integrand = density(mapped) * torch.abs(torch.linalg.det(jacobian))
    reference_volumes = torch.abs(torch.linalg.det(cells[:, 1:] - cells[:, :1])) / 6.0
    return reference_volumes * integrand.reshape(len(cells), samples).mean(dim=1)


def _flat_metrics_cuda(
    transported: torch.Tensor,
    mesh,
    density: TensorDensity,
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    cells = transported[torch.as_tensor(mesh.tetrahedra, device=transported.device)]
    local = simplex_points(samples, seed=seed)
    local_barycentric = np.column_stack((1.0 - local.sum(axis=1), local))
    barycentric = torch.as_tensor(
        local_barycentric, dtype=torch.float64, device=transported.device,
    )
    points = torch.einsum("sa,cad->csd", barycentric, cells).reshape(-1, 3)
    volumes = torch.abs(torch.linalg.det(cells[:, 1:] - cells[:, :1])) / 6.0
    masses = volumes * density(points).reshape(len(cells), samples).mean(dim=1)
    scaled = masses / masses.mean()
    return {
        "flat_mass_residual": float(torch.max(torch.abs(scaled - 1.0)).item()),
        "flat_mass_cv": float((torch.std(masses, correction=0) / masses.mean()).item()),
    }


def _geometry_cuda(transported: torch.Tensor, mesh) -> dict[str, float]:
    device = transported.device
    tetrahedra = torch.as_tensor(mesh.tetrahedra, dtype=torch.long, device=device)
    reference_points = torch.as_tensor(mesh.uvw, dtype=torch.float64, device=device)
    current = transported[tetrahedra[:, 1:]] - transported[tetrahedra[:, :1]]
    reference = reference_points[tetrahedra[:, 1:]] - reference_points[tetrahedra[:, :1]]
    orientation = torch.linalg.det(current) / torch.linalg.det(reference)
    condition = torch.linalg.cond(current)
    start_barycentric = torch.column_stack((1.0 - reference_points.sum(dim=1), reference_points))
    end_barycentric = torch.column_stack((1.0 - transported.sum(dim=1), transported))
    face_mask = torch.isclose(start_barycentric, torch.zeros((), dtype=torch.float64, device=device))
    face_drift = torch.max(torch.abs(end_barycentric[face_mask])) if bool(torch.any(face_mask)) else torch.zeros((), device=device)
    return {
        "minimum_orientation_ratio": float(torch.min(orientation).item()),
        "maximum_cell_condition": float(torch.max(condition).item()),
        "maximum_face_drift": float(face_drift.item()),
    }


def certify_m4_cuda(
    map_tensor: TensorMap,
    mesh,
    density: TensorDensity,
    *,
    samples: tuple[int, int],
    seed: int,
    device: str = "cuda",
) -> dict[str, float]:
    """Run the registered M=4 certificate with device-resident batched tensors."""
    torch_device = torch.device(device)
    source_vertices = torch.as_tensor(mesh.uvw, dtype=torch.float64, device=torch_device)
    with torch.inference_mode():
        transported = map_tensor(source_vertices)
        corner_indices = torch.as_tensor(mesh.corner_indices, dtype=torch.long, device=torch_device)
        transported[corner_indices] = source_vertices[corner_indices]
        geometry = _geometry_cuda(transported, mesh)
        low = pullback_cell_masses_m4_cuda(
            map_tensor, mesh, density, samples=samples[0], seed=seed, device=device,
        )
        high = pullback_cell_masses_m4_cuda(
            map_tensor, mesh, density, samples=samples[1], seed=seed + 1, device=device,
        )
        low_scaled, high_scaled = low / low.mean(), high / high.mean()
        flat = _flat_metrics_cuda(
            transported, mesh, density, samples=samples[1], seed=seed + 1701,
        )
        return {
            **geometry,
            "independent_mass_residual_low": float(torch.max(torch.abs(low_scaled - 1.0)).item()),
            "independent_mass_residual_high": float(torch.max(torch.abs(high_scaled - 1.0)).item()),
            "mass_refinement_disagreement": float(torch.max(torch.abs(low_scaled - high_scaled)).item()),
            **flat,
        }
