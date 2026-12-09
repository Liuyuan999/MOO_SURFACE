"""Positive normalized piecewise-linear density caches for M=4 SURFACE."""

from __future__ import annotations

from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc
try:
    import torch
except ImportError:  # The transport-only DOLFINx environment is CPU-only.
    torch = None

from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.geometry.reconstruction_nd import LocalWendlandP2ND, area_factor_nd

Array = np.ndarray

@lru_cache(maxsize=None)
def _density_geometry(level: int):
    mesh = tetrahedral_lattice(level)
    cells = mesh.tetrahedra
    matrices = mesh.uvw[cells[:, 1:]] - mesh.uvw[cells[:, :1]]
    volumes = np.abs(np.linalg.det(matrices)) / 6.0
    return mesh, cells, volumes

@lru_cache(maxsize=None)
def _locator_geometry(level: int):
    mesh, cells, _ = _density_geometry(level)
    integer = np.rint(mesh.uvw * level).astype(int)
    side = level + 1
    candidates = [[] for _ in range(side ** 3)]
    for cell_index, cell in enumerate(cells):
        lower = integer[cell].min(axis=0)
        upper = integer[cell].max(axis=0)
        for i in range(lower[0], upper[0] + 1):
            for j in range(lower[1], upper[1] + 1):
                for k in range(lower[2], upper[2] + 1):
                    candidates[(i * side + j) * side + k].append(cell_index)
    width = max(len(items) for items in candidates)
    table = np.full((side ** 3, width), -1, dtype=np.int64)
    for key, items in enumerate(candidates):
        if items:
            table[key, :len(items)] = items
    cell_points = mesh.uvw[cells]
    origins = cell_points[:, 3]
    matrices = cell_points[:, :3] - origins[:, None, :]
    inverses = np.linalg.inv(matrices)
    return table, origins, inverses, cells

@dataclass
class PiecewiseLinearDensityM4:
    level: int
    values: Array
    unnormalized_integral: float
    _locator: tuple[Array, Array, Array, Array] = field(repr=False)

    @classmethod
    def from_area_samples(cls, level: int, areas: Array) -> "PiecewiseLinearDensityM4":
        mesh, cells, volumes = _density_geometry(level)
        raw = np.maximum(np.asarray(areas, dtype=float), 1e-15)
        if raw.shape != (len(mesh.uvw),):
            raise ValueError("area sample count does not match the M=4 density-cache lattice")
        integral = float(np.sum(volumes * raw[cells].mean(axis=1)))
        if not np.isfinite(integral) or integral <= 0.0:
            raise ValueError("M=4 density cache has nonpositive or nonfinite mass")
        return cls(level, raw / integral, integral, _locator_geometry(level))

    def _interpolation(self, uvw: Array) -> tuple[Array, Array]:
        points = np.atleast_2d(np.asarray(uvw, dtype=float))
        if points.shape[1] != 3 or np.any(points < -1e-12) or np.any(points.sum(axis=1) > 1.0 + 1e-12):
            raise ValueError("density evaluated outside the M=4 reference simplex")
        table, origins, inverses, cells = self._locator
        side = self.level + 1
        integer = np.floor(np.clip(points * self.level, 0.0, self.level)).astype(int)
        keys = (integer[:, 0] * side + integer[:, 1]) * side + integer[:, 2]
        candidates = table[keys]
        safe_candidates = np.maximum(candidates, 0)
        delta = points[:, None, :] - origins[safe_candidates]
        leading = np.einsum("nki,nkij->nkj", delta, inverses[safe_candidates])
        barycentric_all = np.concatenate(
            (leading, 1.0 - leading.sum(axis=2, keepdims=True)), axis=2,
        )
        valid = (
            (candidates >= 0)
            & np.all(barycentric_all >= -1e-10, axis=2)
            & np.all(barycentric_all <= 1.0 + 1e-10, axis=2)
        )
        found = np.any(valid, axis=1)
        if not np.all(found):
            raise ValueError("structured M=4 density locator missed an in-simplex point")
        selected = np.argmax(valid, axis=1)
        simplex = candidates[np.arange(len(points)), selected]
        barycentric = barycentric_all[np.arange(len(points)), selected]
        vertices = cells[simplex]
        return vertices, barycentric

    def __call__(self, uvw: Array) -> Array:
        vertices, barycentric = self._interpolation(uvw)
        return np.sum(barycentric * self.values[vertices], axis=1)


@dataclass(frozen=True)
class DampedCacheDensityM4:
    caches: tuple[PiecewiseLinearDensityM4, ...]
    alpha: float

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("damping must lie in (0, 1]")

    def __call__(self, uvw: Array) -> Array:
        points = np.atleast_2d(np.asarray(uvw, dtype=float))
        if not self.caches:
            return np.full(len(points), 6.0)
        first = self.caches[0]
        if any(cache.level != first.level for cache in self.caches):
            density = np.full(len(points), 6.0)
            for cache in self.caches:
                density = (1.0 - self.alpha) * density + self.alpha * cache(points)
            return density
        vertices, barycentric = first._interpolation(points)
        cache_values = np.stack([cache.values[vertices] for cache in self.caches])
        interpolated = np.einsum("nv,knv->kn", barycentric, cache_values)
        decay = 1.0 - self.alpha
        powers = decay ** np.arange(len(self.caches) - 1, -1, -1)
        return decay ** len(self.caches) * 6.0 + self.alpha * np.sum(powers[:, None] * interpolated, axis=0)


def _volume_sobol_points_m4(count: int, *, seed: int) -> Array:
    power = int(np.ceil(np.log2(count)))
    uniform = qmc.Sobol(4, scramble=True, seed=seed).random_base2(power)[:count]
    exponential = -np.log(np.clip(uniform, np.finfo(float).tiny, 1.0))
    barycentric = exponential / exponential.sum(axis=1, keepdims=True)
    return barycentric[:, 1:]


@dataclass(frozen=True)
class ContinuousReconstructionDensityM4:
    """Damped normalized PF-area densities evaluated from smooth charts directly."""

    reconstructions: tuple[LocalWendlandP2ND, ...]
    normalizers: tuple[float, ...]
    normalization_disagreements: tuple[float, ...]
    alpha: float
    finite_difference_step: float
    floor: float = 1.0e-15

    @classmethod
    def empty(cls, *, alpha: float, finite_difference_step: float) -> "ContinuousReconstructionDensityM4":
        if not 0.0 < alpha <= 1.0 or finite_difference_step <= 0.0:
            raise ValueError("invalid continuous M=4 density settings")
        return cls((), (), (), alpha, finite_difference_step)

    def append(
        self, reconstruction: LocalWendlandP2ND, *, samples: int, seed: int,
    ) -> "ContinuousReconstructionDensityM4":
        if samples < 2:
            raise ValueError("continuous density normalization requires at least two points")
        training = _volume_sobol_points_m4(samples, seed=seed)
        raw = np.maximum(
            area_factor_nd(reconstruction, training, self.finite_difference_step),
            self.floor,
        )
        integral = float(np.mean(raw) / 6.0)
        if not np.isfinite(integral) or integral <= 0.0:
            raise ValueError("continuous M=4 density has invalid normalization")
        heldout = _volume_sobol_points_m4(samples, seed=seed + 1)
        check = np.maximum(
            area_factor_nd(reconstruction, heldout, self.finite_difference_step),
            self.floor,
        )
        disagreement = abs(float(np.mean(check) / (6.0 * integral)) - 1.0)
        return ContinuousReconstructionDensityM4(
            self.reconstructions + (reconstruction,),
            self.normalizers + (integral,),
            self.normalization_disagreements + (disagreement,),
            self.alpha, self.finite_difference_step, self.floor,
        )

    def __call__(self, uvw: Array) -> Array:
        points = np.atleast_2d(np.asarray(uvw, dtype=float))
        density = np.full(len(points), 6.0)
        for reconstruction, normalizer in zip(self.reconstructions, self.normalizers):
            raw = np.maximum(
                area_factor_nd(reconstruction, points, self.finite_difference_step),
                self.floor,
            )
            target = raw / normalizer
            density = (1.0 - self.alpha) * density + self.alpha * target
        return density

    def normalization_error(self, *, samples: int, seed: int) -> float:
        points = _volume_sobol_points_m4(samples, seed=seed)
        return abs(float(np.mean(self(points)) / 6.0) - 1.0)

    def normalization_error_accelerated(
        self, *, samples: int, seed: int, device: str = "cuda", batch_size: int = 2048,
    ) -> float:
        """Evaluate the independent normalization check on a torch device."""
        from surface.transport.cuda_certificate_m4 import tensorize_density_m4
        torch_device = torch.device(device)
        evaluator = tensorize_density_m4(
            self, device=torch_device, evaluation_batch_size=batch_size,
        )
        points = torch.as_tensor(
            _volume_sobol_points_m4(samples, seed=seed),
            dtype=torch.float64, device=torch_device,
        )
        with torch.inference_mode():
            return abs(float(torch.mean(evaluator(points)).item() / 6.0) - 1.0)

    def append_accelerated(
        self, reconstruction: LocalWendlandP2ND, *, samples: int, seed: int,
        device: str = "cuda", batch_size: int = 2048,
    ) -> "ContinuousReconstructionDensityM4":
        """Normalize a component with the registered CUDA chart evaluator."""
        if samples < 2:
            raise ValueError("continuous density normalization requires at least two points")
        if torch is None:
            raise RuntimeError("accelerated M=4 density normalization requires PyTorch")
        from surface.geometry.reconstruction_nd import RadialS4WendlandP2M4
        from surface.transport.cuda_certificate_m4 import (
            TorchLocalWendlandP2ND, TorchRadialS4WendlandP2M4,
        )
        torch_device = torch.device(device)
        adapter = (
            TorchRadialS4WendlandP2M4.from_reconstruction(
                reconstruction, device=torch_device, evaluation_batch_size=batch_size,
            )
            if isinstance(reconstruction, RadialS4WendlandP2M4)
            else TorchLocalWendlandP2ND.from_reconstruction(
                reconstruction, device=torch_device, evaluation_batch_size=batch_size,
            )
        )

        def estimate(points: Array) -> float:
            tensor = torch.as_tensor(points, dtype=torch.float64, device=torch_device)
            with torch.inference_mode():
                raw = torch.clamp_min(
                    adapter.area_factor(tensor, self.finite_difference_step), self.floor,
                )
                return float(torch.mean(raw).item() / 6.0)

        integral = estimate(_volume_sobol_points_m4(samples, seed=seed))
        if not np.isfinite(integral) or integral <= 0.0:
            raise ValueError("continuous M=4 density has invalid normalization")
        heldout_integral = estimate(_volume_sobol_points_m4(samples, seed=seed + 1))
        disagreement = abs(heldout_integral / integral - 1.0)
        return ContinuousReconstructionDensityM4(
            self.reconstructions + (reconstruction,),
            self.normalizers + (integral,),
            self.normalization_disagreements + (disagreement,),
            self.alpha, self.finite_difference_step, self.floor,
        )


@dataclass(frozen=True)
class TorchDampedCacheDensityM4:
    """Tensor-resident evaluation of a same-level damped M=4 cache sequence."""

    level: int
    alpha: float
    table: torch.Tensor
    origins: torch.Tensor
    inverses: torch.Tensor
    cells: torch.Tensor
    values: torch.Tensor
    powers: torch.Tensor

    @classmethod
    def from_density(
        cls, density: DampedCacheDensityM4, *, device: torch.device,
    ) -> "TorchDampedCacheDensityM4":
        if torch is None:
            raise RuntimeError("tensor density evaluation requires PyTorch")
        if not density.caches:
            raise ValueError("a nonempty M=4 density cache is required for tensor conversion")
        first = density.caches[0]
        if any(cache.level != first.level for cache in density.caches):
            raise ValueError("tensor M=4 density requires all caches to use one level")
        table, origins, inverses, cells = first._locator
        decay = 1.0 - density.alpha
        powers = decay ** np.arange(len(density.caches) - 1, -1, -1)
        return cls(
            level=first.level,
            alpha=density.alpha,
            table=torch.as_tensor(table, dtype=torch.int64, device=device),
            origins=torch.as_tensor(origins, dtype=torch.float64, device=device),
            inverses=torch.as_tensor(inverses, dtype=torch.float64, device=device),
            cells=torch.as_tensor(cells, dtype=torch.int64, device=device),
            values=torch.as_tensor(
                np.stack([cache.values for cache in density.caches]),
                dtype=torch.float64, device=device,
            ),
            powers=torch.as_tensor(powers, dtype=torch.float64, device=device),
        )

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        side = self.level + 1
        integer = torch.floor(torch.clamp(points * self.level, 0.0, self.level)).to(torch.int64)
        keys = (integer[:, 0] * side + integer[:, 1]) * side + integer[:, 2]
        candidates = self.table[keys]
        safe_candidates = torch.clamp_min(candidates, 0)
        delta = points[:, None, :] - self.origins[safe_candidates]
        leading = torch.einsum("nki,nkij->nkj", delta, self.inverses[safe_candidates])
        barycentric_all = torch.cat(
            (leading, 1.0 - leading.sum(dim=2, keepdim=True)), dim=2,
        )
        valid = (
            (candidates >= 0)
            & torch.all(barycentric_all >= -1e-10, dim=2)
            & torch.all(barycentric_all <= 1.0 + 1e-10, dim=2)
        )
        found = torch.any(valid, dim=1)
        if not bool(torch.all(found)):
            raise ValueError("tensor M=4 density locator missed an in-simplex point")
        selected = torch.argmax(valid.to(torch.int8), dim=1)
        row = torch.arange(len(points), device=points.device)
        simplex = candidates[row, selected]
        barycentric = barycentric_all[row, selected]
        vertices = self.cells[simplex]
        cache_values = self.values[:, vertices]
        interpolated = torch.einsum("nv,knv->kn", barycentric, cache_values)
        decay = 1.0 - self.alpha
        return decay ** len(self.powers) * 6.0 + self.alpha * torch.sum(
            self.powers[:, None] * interpolated, dim=0,
        )
