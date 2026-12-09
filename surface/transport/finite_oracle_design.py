"""Finite-point designs for a weighted oracle cloud on a simplex.

These algorithms deliberately do not construct a continuous transport map.
They compact one frozen, weighted oracle cloud into exactly ``N`` returned
points.  This makes them useful diagnostics for separating finite-output
resolution from continuous Moser-map accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree
import torch

Array = np.ndarray
NumpyChart = Callable[[Array], Array]
TorchChart = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class FiniteDesignResult:
    barycentric: Array
    diagnostics: dict


def project_simplex(values: Array) -> Array:
    """Euclidean row-wise projection onto the probability simplex."""
    points = np.atleast_2d(np.asarray(values, dtype=float))
    ordered = np.sort(points, axis=1)[:, ::-1]
    cumulative = np.cumsum(ordered, axis=1) - 1.0
    indices = np.arange(1, points.shape[1] + 1)
    positive = ordered - cumulative / indices > 0.0
    rho = positive.sum(axis=1) - 1
    theta = cumulative[np.arange(len(points)), rho] / (rho + 1.0)
    projected = np.maximum(points - theta[:, None], 0.0)
    projected /= projected.sum(axis=1, keepdims=True)
    return projected


def corner_mask(points: Array, *, atol: float = 1.0e-12) -> Array:
    barycentric = np.asarray(points, dtype=float)
    return np.max(barycentric, axis=1) >= 1.0 - atol


def _validate(
    cloud: Array, weights: Array, initial: Array,
) -> tuple[Array, Array, Array, Array]:
    samples = np.asarray(cloud, dtype=float)
    mass = np.asarray(weights, dtype=float).reshape(-1)
    sites = np.asarray(initial, dtype=float)
    if samples.ndim != 2 or sites.ndim != 2 or samples.shape[1] != sites.shape[1]:
        raise ValueError("oracle cloud and sites must have the same simplex dimension")
    if mass.shape != (len(samples),) or np.any(mass < 0.0) or mass.sum() <= 0.0:
        raise ValueError("oracle weights must be nonnegative with positive total")
    if np.min(samples) < -1.0e-10 or np.min(sites) < -1.0e-10:
        raise ValueError("oracle cloud and sites must lie in the simplex")
    if not np.allclose(samples.sum(axis=1), 1.0, atol=1.0e-9):
        raise ValueError("oracle cloud is not barycentric")
    if not np.allclose(sites.sum(axis=1), 1.0, atol=1.0e-9):
        raise ValueError("initial sites are not barycentric")
    mass = mass / mass.sum()
    pinned = corner_mask(sites)
    return samples, mass, sites.copy(), pinned


def weighted_lloyd(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    chart: NumpyChart,
    iterations: int = 40,
    damping: float = 0.8,
) -> FiniteDesignResult:
    """Weighted Lloyd iterations with assignments measured on the PF chart."""
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    if iterations < 1 or not 0.0 < damping <= 1.0:
        raise ValueError("invalid Lloyd settings")
    original = sites.copy()
    cloud_pf = chart(samples)
    history = []
    for iteration in range(iterations):
        assignments = cKDTree(chart(sites)).query(cloud_pf, k=1, workers=-1)[1]
        cell_mass = np.bincount(assignments, weights=mass, minlength=len(sites))
        numerator = np.stack([
            np.bincount(assignments, weights=mass * samples[:, axis], minlength=len(sites))
            for axis in range(samples.shape[1])
        ], axis=1)
        updated = sites.copy()
        active = (~pinned) & (cell_mass > 1.0e-15)
        updated[active] = numerator[active] / cell_mass[active, None]
        sites[active] = (1.0 - damping) * sites[active] + damping * updated[active]
        sites[pinned] = original[pinned]
        sites = project_simplex(sites)
        relative = len(sites) * cell_mass - 1.0
        history.append({
            "iteration": iteration + 1,
            "finite_oracle_r1": float(np.mean(np.abs(relative))),
            "finite_oracle_r2": float(np.sqrt(np.mean(relative**2))),
            "empty_cells": int(np.count_nonzero(cell_mass == 0.0)),
        })
    return FiniteDesignResult(sites, {"iterations": iterations, "history": history})


def kernel_herding(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    chart: NumpyChart,
    candidate_count: int = 4096,
    bandwidth: float | None = None,
    seed: int = 0,
) -> FiniteDesignResult:
    """Greedy kernel herding on the frozen weighted oracle cloud."""
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    rng = np.random.default_rng(seed)
    if candidate_count < len(sites):
        raise ValueError("candidate_count must be at least the returned cardinality")
    if len(samples) > candidate_count:
        # Weighted systematic selection retains the complete finite-oracle support
        # more faithfully than an unweighted random subset.
        cumulative = np.cumsum(mass)
        offset = rng.random() / candidate_count
        quantiles = offset + np.arange(candidate_count) / candidate_count
        candidate_indices = np.searchsorted(cumulative, quantiles, side="right")
        candidates = samples[np.minimum(candidate_indices, len(samples) - 1)]
    else:
        candidates = samples.copy()
    candidate_pf = chart(candidates)
    cloud_pf = chart(samples)
    if bandwidth is None:
        probe = candidate_pf[rng.choice(len(candidate_pf), min(512, len(candidate_pf)), replace=False)]
        distances = np.linalg.norm(probe[:, None] - probe[None, :], axis=2)
        positive = distances[distances > 0.0]
        bandwidth = float(np.median(positive)) if len(positive) else 1.0
    bandwidth = max(float(bandwidth), 1.0e-12)
    target_mean = np.zeros(len(candidates))
    for start in range(0, len(samples), 2048):
        block = cloud_pf[start:start + 2048]
        squared = np.sum((candidate_pf[:, None] - block[None, :]) ** 2, axis=2)
        target_mean += np.exp(-0.5 * squared / bandwidth**2) @ mass[start:start + len(block)]

    selected = [sites[index] for index in np.flatnonzero(pinned)]
    selected_pf = [chart(np.asarray(selected))[index] for index in range(len(selected))]
    repulsion = np.zeros(len(candidates))
    for point in selected_pf:
        squared = np.sum((candidate_pf - point) ** 2, axis=1)
        repulsion += np.exp(-0.5 * squared / bandwidth**2)
    chosen = np.zeros(len(candidates), dtype=bool)
    while len(selected) < len(sites):
        count = len(selected)
        score = target_mean - repulsion / max(count, 1)
        score[chosen] = -np.inf
        index = int(np.argmax(score))
        chosen[index] = True
        selected.append(candidates[index])
        squared = np.sum((candidate_pf - candidate_pf[index]) ** 2, axis=1)
        repulsion += np.exp(-0.5 * squared / bandwidth**2)
    # Restore the repository's original vertex order: free sites first retain the
    # selected design; pinned corners occupy their registered positions.
    output = sites.copy()
    output[pinned] = sites[pinned]
    output[~pinned] = np.asarray(selected[len(selected_pf):])
    return FiniteDesignResult(output, {
        "candidate_count": int(len(candidates)),
        "bandwidth": bandwidth,
        "kernel": "isotropic_rbf_in_pf_coordinates",
    })


def sliced_rearrangement(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    iterations: int = 40,
    directions_per_iteration: int = 32,
    step_size: float = 0.5,
    seed: int = 0,
) -> FiniteDesignResult:
    """Finite sliced-Wasserstein quantile matching in barycentric coordinates."""
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    original = sites.copy()
    rng = np.random.default_rng(seed)
    quantiles = (np.arange(len(sites), dtype=float) + 0.5) / len(sites)
    for _ in range(iterations):
        displacement = np.zeros_like(sites)
        for _ in range(directions_per_iteration):
            direction = rng.normal(size=sites.shape[1])
            direction -= direction.mean()
            direction /= max(np.linalg.norm(direction), 1.0e-15)
            target_projection = samples @ direction
            order = np.argsort(target_projection)
            cumulative = np.cumsum(mass[order])
            targets = np.interp(quantiles, cumulative, target_projection[order])
            source_projection = sites @ direction
            source_order = np.argsort(source_projection)
            displacement[source_order] += (targets - source_projection[source_order])[:, None] * direction
        sites += step_size * displacement / directions_per_iteration
        sites = project_simplex(sites)
        sites[pinned] = original[pinned]
    return FiniteDesignResult(sites, {
        "iterations": iterations,
        "directions_per_iteration": directions_per_iteration,
        "step_size": step_size,
    })


def sliced_rearrangement_torch(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    iterations: int = 60,
    directions_per_iteration: int = 8,
    step_size: float = 0.6,
    seed: int = 0,
    device: str = "cuda",
) -> FiniteDesignResult:
    """GPU-capable sliced rearrangement for large finite oracle clouds."""
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype = torch.float64 if device == "cpu" else torch.float32
    samples_t = torch.as_tensor(samples, dtype=dtype, device=device)
    mass_t = torch.as_tensor(mass, dtype=dtype, device=device)
    sites_t = torch.as_tensor(sites, dtype=dtype, device=device)
    original_t = sites_t.clone()
    pinned_t = torch.as_tensor(pinned, dtype=torch.bool, device=device)
    quantiles = (torch.arange(len(sites), dtype=dtype, device=device) + 0.5) / len(sites)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    for _ in range(iterations):
        displacement = torch.zeros_like(sites_t)
        for _ in range(directions_per_iteration):
            direction = torch.randn(
                sites_t.shape[1], dtype=dtype, device=device, generator=generator,
            )
            direction -= direction.mean()
            direction /= torch.clamp(torch.linalg.vector_norm(direction), min=1.0e-15)
            target_projection = samples_t @ direction
            target_sorted, target_order = torch.sort(target_projection)
            cumulative = torch.cumsum(mass_t[target_order], dim=0)
            upper = torch.searchsorted(cumulative, quantiles, right=False)
            upper = torch.clamp(upper, 0, len(samples_t) - 1)
            lower = torch.clamp(upper - 1, 0, len(samples_t) - 1)
            cumulative_lower = torch.where(
                upper > 0, cumulative[lower], torch.zeros_like(quantiles),
            )
            denominator = torch.clamp(
                cumulative[upper] - cumulative_lower, min=1.0e-15,
            )
            fraction = torch.clamp(
                (quantiles - cumulative_lower) / denominator, 0.0, 1.0,
            )
            target_quantiles = target_sorted[lower] + fraction * (
                target_sorted[upper] - target_sorted[lower]
            )
            source_projection = sites_t @ direction
            _, source_order = torch.sort(source_projection)
            displacement[source_order] += (
                target_quantiles - source_projection[source_order]
            )[:, None] * direction
        sites_t += step_size * displacement / directions_per_iteration
        ordered, _ = torch.sort(sites_t, dim=1, descending=True)
        cumulative = torch.cumsum(ordered, dim=1) - 1.0
        indices = torch.arange(
            1, sites_t.shape[1] + 1, dtype=dtype, device=device,
        )
        positive = ordered - cumulative / indices[None, :] > 0.0
        rho = positive.sum(dim=1) - 1
        theta = cumulative.gather(1, rho[:, None]).squeeze(1) / (rho.to(dtype) + 1.0)
        sites_t = torch.clamp(sites_t - theta[:, None], min=0.0)
        sites_t /= sites_t.sum(dim=1, keepdim=True)
        sites_t[pinned_t] = original_t[pinned_t]
    return FiniteDesignResult(sites_t.cpu().double().numpy(), {
        "iterations": iterations,
        "directions_per_iteration": directions_per_iteration,
        "step_size": step_size,
        "device": device,
        "implementation": "torch_sorted_weighted_projection_quantiles",
    })


def laguerre_capacity_lloyd_torch(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    chart_torch: TorchChart,
    cloud_features: Array | None = None,
    outer_iterations: int = 30,
    dual_steps: int = 6,
    dual_step_size: float = 0.5,
    site_damping: float = 0.5,
    batch_size: int = 4096,
    device: str = "cuda",
) -> FiniteDesignResult:
    """Streaming power-cell capacity Lloyd iterations on a finite oracle.

    Dual offsets seek equal target mass in Laguerre cells while each free site
    moves toward the barycentric mean of its assigned oracle mass. Distance
    blocks are discarded, avoiding a materialized Q-by-N coupling.
    """
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if min(outer_iterations, dual_steps, batch_size) < 1:
        raise ValueError("iteration counts and batch_size must be positive")
    if dual_step_size <= 0.0 or not 0.0 < site_damping <= 1.0:
        raise ValueError("invalid Laguerre capacity settings")
    dtype = torch.float64 if device == "cpu" else torch.float32
    samples_t = torch.as_tensor(samples, dtype=dtype, device=device)
    mass_t = torch.as_tensor(mass, dtype=dtype, device=device)
    sites_t = torch.as_tensor(sites, dtype=dtype, device=device)
    original_t = sites_t.clone()
    pinned_t = torch.as_tensor(pinned, dtype=torch.bool, device=device)
    if cloud_features is None:
        features_t = chart_torch(samples_t)
    else:
        features = np.asarray(cloud_features, dtype=float)
        if features.shape[0] != len(samples):
            raise ValueError("cloud_features must have one row per oracle point")
        features_t = torch.as_tensor(features, dtype=dtype, device=device)
    target = 1.0 / len(sites)
    potential = torch.zeros(len(sites), dtype=dtype, device=device)
    history = []

    def assign(current_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cell_mass = torch.zeros(len(sites), dtype=dtype, device=device)
        numerator = torch.zeros_like(sites_t)
        site_norm = torch.sum(current_features * current_features, dim=1)
        for start in range(0, len(samples_t), batch_size):
            stop = min(start + batch_size, len(samples_t))
            block = features_t[start:stop]
            squared = (
                torch.sum(block * block, dim=1, keepdim=True)
                + site_norm[None, :]
                - 2.0 * block @ current_features.T
                - potential[None, :]
            )
            owner = torch.argmin(squared, dim=1)
            block_mass = mass_t[start:stop]
            cell_mass.scatter_add_(0, owner, block_mass)
            numerator.index_add_(
                0, owner, block_mass[:, None] * samples_t[start:stop],
            )
        return cell_mass, numerator

    with torch.no_grad():
        initial_features = chart_torch(sites_t)
        distances = torch.cdist(initial_features, initial_features)
        distances.fill_diagonal_(torch.inf)
        nearest = torch.min(distances, dim=1).values
        scale = torch.clamp(
            torch.median(nearest) ** 2 if len(nearest)
            else torch.tensor(1.0, dtype=dtype, device=device),
            min=1.0e-10,
        )
        for outer in range(outer_iterations):
            current_features = chart_torch(sites_t)
            for _ in range(dual_steps):
                cell_mass, numerator = assign(current_features)
                log_ratio = torch.log(torch.clamp(
                    target / torch.clamp(cell_mass, min=1.0e-12),
                    min=0.1, max=10.0,
                ))
                potential += dual_step_size * scale * log_ratio
                potential -= potential.mean()
            cell_mass, numerator = assign(current_features)
            active = (~pinned_t) & (cell_mass > 1.0e-12)
            centroids = numerator[active] / cell_mass[active, None]
            sites_t[active] = (
                (1.0 - site_damping) * sites_t[active]
                + site_damping * centroids
            )
            sites_t = torch.clamp(sites_t, min=0.0)
            sites_t /= sites_t.sum(dim=1, keepdim=True)
            sites_t[pinned_t] = original_t[pinned_t]
            relative = len(sites) * cell_mass - 1.0
            history.append({
                "outer_iteration": outer + 1,
                "finite_oracle_r1": float(torch.mean(torch.abs(relative)).cpu()),
                "finite_oracle_r2": float(torch.sqrt(torch.mean(relative**2)).cpu()),
                "empty_cells": int(torch.count_nonzero(cell_mass <= 1.0e-12).cpu()),
                "potential_range": float((potential.max() - potential.min()).cpu()),
            })
    return FiniteDesignResult(sites_t.cpu().double().numpy(), {
        "outer_iterations": outer_iterations,
        "dual_steps": dual_steps,
        "dual_step_size": dual_step_size,
        "site_damping": site_damping,
        "batch_size": batch_size,
        "device": device,
        "dual_length_scale_squared": float(scale.cpu()),
        "history": history,
        "interpretation": "finite weighted Laguerre capacity Lloyd; no continuous density query",
    })


def balanced_sinkhorn_lloyd(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    chart_torch: TorchChart,
    outer_iterations: int = 24,
    sinkhorn_iterations: int = 160,
    entropy_factors: tuple[float, ...] = (0.2, 0.1, 0.05, 0.02),
    damping: float = 0.8,
    device: str = "cuda",
) -> FiniteDesignResult:
    """Equal-capacity entropic OT followed by barycentric atom updates.

    Every frozen oracle sample supplies its prescribed mass and every returned
    atom receives mass ``1/N`` in the regularized coupling. The entropy is
    annealed across outer iterations. This is a sampled semi-discrete-OT
    diagnostic, not an exact continuous Laguerre-cell solver.
    """
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if outer_iterations < 1 or sinkhorn_iterations < 1 or not 0.0 < damping <= 1.0:
        raise ValueError("invalid balanced Sinkhorn settings")
    dtype = torch.float64 if device == "cpu" else torch.float32
    cloud_t = torch.as_tensor(samples, dtype=dtype, device=device)
    mass_t = torch.as_tensor(mass, dtype=dtype, device=device)
    sites_t = torch.as_tensor(sites, dtype=dtype, device=device)
    original_t = sites_t.clone()
    pinned_t = torch.as_tensor(pinned, dtype=torch.bool, device=device)
    cloud_pf = chart_torch(cloud_t)
    with torch.no_grad():
        initial_pf = chart_torch(sites_t)
        pairwise = torch.cdist(initial_pf, initial_pf)
        positive = pairwise[pairwise > 0.0]
        scale = torch.clamp(
            torch.median(positive) ** 2 if len(positive)
            else torch.tensor(1.0, dtype=dtype, device=device),
            min=1.0e-10,
        )
    log_a = torch.log(torch.clamp(mass_t, min=torch.finfo(dtype).tiny))
    log_b = torch.full(
        (len(sites),), -np.log(len(sites)), dtype=dtype, device=device,
    )
    history = []
    for outer in range(outer_iterations):
        stage = min(
            len(entropy_factors) - 1,
            outer * len(entropy_factors) // outer_iterations,
        )
        epsilon = float(entropy_factors[stage]) * scale
        cost = torch.cdist(cloud_pf, chart_torch(sites_t)) ** 2
        log_kernel = -cost / epsilon
        log_u = torch.zeros_like(log_a)
        log_v = torch.zeros_like(log_b)
        for _ in range(sinkhorn_iterations):
            log_u = log_a - torch.logsumexp(
                log_kernel + log_v[None, :], dim=1,
            )
            log_v = log_b - torch.logsumexp(
                log_kernel + log_u[:, None], dim=0,
            )
        coupling = torch.exp(log_u[:, None] + log_kernel + log_v[None, :])
        column_mass = coupling.sum(dim=0)
        updated = coupling.T @ cloud_t / torch.clamp(
            column_mass[:, None], min=1.0e-15,
        )
        sites_t = (1.0 - damping) * sites_t + damping * updated
        sites_t = torch.clamp(sites_t, min=0.0)
        sites_t /= sites_t.sum(dim=1, keepdim=True)
        sites_t[pinned_t] = original_t[pinned_t]
        if outer in {0, outer_iterations - 1} or (
            (outer + 1) % max(outer_iterations // 6, 1) == 0
        ):
            row_error = torch.max(torch.abs(coupling.sum(dim=1) - mass_t))
            column_error = torch.max(
                torch.abs(column_mass - torch.exp(log_b)),
            )
            history.append({
                "outer_iteration": outer + 1,
                "entropy_factor": float(entropy_factors[stage]),
                "maximum_row_marginal_error": float(row_error.cpu()),
                "maximum_column_marginal_error": float(column_error.cpu()),
            })
    return FiniteDesignResult(sites_t.cpu().double().numpy(), {
        "outer_iterations": outer_iterations,
        "sinkhorn_iterations": sinkhorn_iterations,
        "entropy_factors": list(entropy_factors),
        "damping": damping,
        "device": device,
        "history": history,
        "interpretation": "finite weighted cloud to equal-mass atoms; entropic sampled semi-discrete OT",
    })


def _torch_sites(
    logits: torch.Tensor, initial: torch.Tensor, free: torch.Tensor,
) -> torch.Tensor:
    sites = initial.clone()
    sites[free] = torch.softmax(logits, dim=1)
    return sites


def support_points(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    chart_torch: TorchChart,
    iterations: int = 200,
    learning_rate: float = 0.03,
    device: str = "cuda",
) -> FiniteDesignResult:
    """Energy-distance support points optimized against a finite oracle."""
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype = torch.float64 if device == "cpu" else torch.float32
    cloud_t = torch.as_tensor(samples, dtype=dtype, device=device)
    weights_t = torch.as_tensor(mass, dtype=dtype, device=device)
    initial_t = torch.as_tensor(sites, dtype=dtype, device=device)
    free = torch.as_tensor(np.flatnonzero(~pinned), dtype=torch.long, device=device)
    logits = torch.log(torch.clamp(initial_t[free], min=1.0e-8)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam((logits,), lr=learning_rate)
    cloud_pf = chart_torch(cloud_t).detach()
    history = []
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        current = _torch_sites(logits, initial_t, free)
        current_pf = chart_torch(current)
        target_distance = torch.cdist(current_pf, cloud_pf)
        target_term = 2.0 * torch.sum(target_distance * weights_t[None, :]) / len(sites)
        pairwise = torch.cdist(current_pf, current_pf)
        repulsion = torch.sum(pairwise) / (len(sites) ** 2)
        loss = target_term - repulsion
        loss.backward()
        optimizer.step()
        if iteration in {0, iterations - 1} or (iteration + 1) % max(iterations // 5, 1) == 0:
            history.append({"iteration": iteration + 1, "energy_objective": float(loss.detach().cpu())})
    output = _torch_sites(logits, initial_t, free).detach().cpu().double().numpy()
    return FiniteDesignResult(output, {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "device": device,
        "history": history,
    })


def soft_voronoi_mass_descent(
    cloud: Array,
    weights: Array,
    initial: Array,
    *,
    chart_torch: TorchChart,
    iterations: int = 240,
    learning_rate: float = 0.02,
    temperature_factors: tuple[float, ...] = (0.2, 0.1, 0.05, 0.02),
    quantization_weight: float = 0.02,
    device: str = "cuda",
) -> FiniteDesignResult:
    """Annealed differentiable approximation to finite Voronoi-mass balance."""
    samples, mass, sites, pinned = _validate(cloud, weights, initial)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype = torch.float64 if device == "cpu" else torch.float32
    cloud_t = torch.as_tensor(samples, dtype=dtype, device=device)
    weights_t = torch.as_tensor(mass, dtype=dtype, device=device)
    initial_t = torch.as_tensor(sites, dtype=dtype, device=device)
    free = torch.as_tensor(np.flatnonzero(~pinned), dtype=torch.long, device=device)
    logits = torch.log(torch.clamp(initial_t[free], min=1.0e-8)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam((logits,), lr=learning_rate)
    cloud_pf = chart_torch(cloud_t).detach()
    with torch.no_grad():
        initial_pf = chart_torch(initial_t)
        pairwise = torch.cdist(initial_pf, initial_pf)
        positive = pairwise[pairwise > 0.0]
        scale = torch.median(positive) ** 2 if len(positive) else torch.tensor(1.0, device=device)
        scale = torch.clamp(scale, min=1.0e-10)
    stages = len(temperature_factors)
    per_stage = max(1, iterations // stages)
    history = []
    for iteration in range(iterations):
        stage = min(iteration // per_stage, stages - 1)
        temperature = float(temperature_factors[stage]) * scale
        optimizer.zero_grad(set_to_none=True)
        current = _torch_sites(logits, initial_t, free)
        current_pf = chart_torch(current)
        squared = torch.cdist(cloud_pf, current_pf) ** 2
        assignment = torch.softmax(-squared / temperature, dim=1)
        cell_mass = torch.sum(weights_t[:, None] * assignment, dim=0)
        relative = len(sites) * cell_mass - 1.0
        mass_loss = torch.mean(relative**2)
        quantization = torch.sum(weights_t[:, None] * assignment * squared) / scale
        loss = mass_loss + quantization_weight * quantization
        loss.backward()
        optimizer.step()
        if iteration in {0, iterations - 1} or (iteration + 1) % max(iterations // 8, 1) == 0:
            history.append({
                "iteration": iteration + 1,
                "temperature_factor": float(temperature_factors[stage]),
                "soft_mass_r2": float(torch.sqrt(mass_loss).detach().cpu()),
                "objective": float(loss.detach().cpu()),
            })
    output = _torch_sites(logits, initial_t, free).detach().cpu().double().numpy()
    return FiniteDesignResult(output, {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "temperature_factors": list(temperature_factors),
        "quantization_weight": quantization_weight,
        "device": device,
        "history": history,
    })
