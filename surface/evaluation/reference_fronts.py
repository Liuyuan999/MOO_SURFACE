"""Independent canonical reference fronts for benchmark evaluation."""

from __future__ import annotations

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

Array = np.ndarray


def canonical_reference_front(problem, *, partitions: int = 24) -> tuple[Array, dict]:
    """Return a deterministic task reference independent of every compared method."""
    name, objectives = problem.spec.name, problem.spec.objectives
    raw = problem.raw_problem
    if name.startswith("zdt"):
        front = np.asarray(raw.pareto_front(), dtype=float)
        source = "pymoo canonical analytic front"
    elif name in {"dtlz1", "dtlz2", "dtlz3", "dtlz4"}:
        directions = get_reference_directions("das-dennis", objectives, n_partitions=partitions)
        front = np.asarray(raw.pareto_front(ref_dirs=directions), dtype=float)
        source = f"pymoo analytic front on Das-Dennis partition {partitions}"
    elif name in {"dtlz5", "dtlz6"}:
        theta = np.linspace(0.0, 0.5 * np.pi, max(257, 32 * partitions + 1))
        angles = np.full((len(theta), objectives - 1), 0.25 * np.pi)
        angles[:, 0] = theta
        columns = []
        sine_product = np.ones(len(theta))
        for index in range(objectives - 1):
            columns.append(sine_product * np.cos(angles[:, index]))
            sine_product *= np.sin(angles[:, index])
        columns.append(sine_product)
        front = np.column_stack(columns)
        source = "analytic degenerate DTLZ5/6 curve (stress reference)"
    elif name == "dtlz7":
        intervals = ((0.0, 0.251412), (0.631627, 0.859401))
        per_interval = max(5, min(12, partitions // 2))
        axis = np.concatenate([np.linspace(a, b, per_interval) for a, b in intervals])
        mesh = np.meshgrid(*(axis for _ in range(objectives - 1)), indexing="ij")
        leading = np.column_stack([item.ravel() for item in mesh])
        last = 2.0 * objectives - np.sum(
            leading * (1.0 + np.sin(3.0 * np.pi * leading)), axis=1
        )
        candidates = np.column_stack((leading, last))
        keep = NonDominatedSorting().do(candidates, only_non_dominated_front=True)
        front = candidates[keep]
        source = "analytic g=1 disconnected DTLZ7 stress reference"
    elif name in {"re21", "re22", "re33", "re37", "re41", "re42"}:
        front = np.atleast_2d(np.loadtxt(raw.reference_front_path)).astype(float)
        source = (
            "official reproblems approximated Pareto front "
            f"at revision {raw.reproblem_revision}"
        )
    else:
        raise ValueError(f"no canonical reference-front builder for {name}")
    if front.ndim != 2 or front.shape[1] != objectives or not np.all(np.isfinite(front)):
        raise RuntimeError(f"invalid reference front for {name} M={objectives}")
    return front, {
        "source": source,
        "points": len(front),
        "independent_of_methods": True,
        "objective_orientation": "all_minimization",
    }


def metric_objectives(
    problem, objectives: Array, normalization: dict | None = None,
) -> Array:
    """Map raw objectives into the task's frozen comparison coordinates."""
    points = np.asarray(objectives, dtype=float)
    if problem.spec.family != "engineering":
        return points
    if normalization is not None and "normalization_origin" in normalization:
        ideal = np.asarray(normalization["normalization_origin"], dtype=float)
        scale = np.asarray(normalization["normalization_scale"], dtype=float)
    else:
        raw = problem.raw_problem
        ideal = np.asarray(raw.official_ideal_point, dtype=float)
        nadir = np.asarray(raw.official_nadir_point, dtype=float)
        scale = nadir - ideal
    if ideal.shape != (problem.spec.objectives,) or np.any(scale <= 0.0):
        raise RuntimeError("official engineering ideal/nadir points are invalid")
    return (points - ideal) / scale


def engineering_metric_contract(problem, reference: Array, policy: str) -> dict:
    """Freeze an affine metric map from source data, never compared methods."""
    if problem.spec.family != "engineering":
        return {"metric_normalization": "raw_objectives"}
    points = np.asarray(reference, dtype=float)
    if policy.startswith("official_ideal_nadir_affine"):
        raw = problem.raw_problem
        origin = np.asarray(raw.official_ideal_point, dtype=float)
        upper = np.asarray(raw.official_nadir_point, dtype=float)
        source = "official reproblems ideal/nadir files"
    elif policy == "canonical_reference_extrema_affine_v1":
        origin = np.min(points, axis=0)
        upper = np.max(points, axis=0)
        source = "componentwise extrema of the immutable official approximated front"
    else:
        raise ValueError(f"unsupported engineering metric normalization policy {policy!r}")
    scale = upper - origin
    if origin.shape != (problem.spec.objectives,) or np.any(scale <= 0.0):
        raise RuntimeError("engineering metric normalization has a nonpositive span")
    return {
        "metric_normalization": policy,
        "normalization_policy": policy,
        "normalization_origin": origin.tolist(),
        "normalization_scale": scale.tolist(),
        "normalization_source": source,
        "normalization_independent_of_methods": True,
    }

def reference_hypervolume_point(front: Array, *, margin: float = 0.1) -> Array:
    """Derive and freeze a dominated reference point from the independent front only."""
    points = np.asarray(front, dtype=float)
    span = np.ptp(points, axis=0)
    scale = np.maximum(span, np.maximum(np.abs(points).max(axis=0), 1.0))
    return points.max(axis=0) + margin * scale
