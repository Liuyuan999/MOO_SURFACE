"""Common set-quality metrics with explicit minimization conventions."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def _points(values: Array, name: str) -> Array:
    points = np.asarray(values, dtype=float)
    if points.ndim != 2 or len(points) == 0 or not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must be a nonempty finite (n_points, objectives) array")
    return points


def nearest_distances(query: Array, candidates: Array) -> Array:
    query_points = _points(query, "query")
    candidate_points = _points(candidates, "candidates")
    if query_points.shape[1] != candidate_points.shape[1]:
        raise ValueError("point sets must have the same objective dimension")
    distances = np.linalg.norm(query_points[:, None, :] - candidate_points[None, :, :], axis=2)
    return distances.min(axis=1)


def inverted_generational_distance(approximation: Array, reference: Array) -> float:
    """Mean distance from independent reference points to the approximation."""
    return float(nearest_distances(reference, approximation).mean())


def fill_distance(samples: Array, reference: Array) -> float:
    """Maximum reference-to-sample distance (the discrete fill-distance proxy)."""
    return float(nearest_distances(reference, samples).max())


def spacing(samples: Array) -> float:
    """Deb-style nearest-neighbour spacing standard deviation."""
    points = _points(samples, "samples")
    if len(points) < 2:
        return 0.0
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    return float(np.sqrt(np.mean((nearest - nearest.mean()) ** 2)))


def uniformity(samples: Array) -> float:
    """UMOD minimum pairwise-distance indicator (larger is better).

    This reproduces ``compute_lmin`` from the authors' LibMOON source. It
    intentionally operates in the coordinates supplied by the caller; any
    normalization must therefore be explicit in the evaluation protocol.
    """
    points = _points(samples, "samples")
    if len(points) < 2:
        raise ValueError("uniformity requires at least two points")
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return float(np.min(distances))


def smooth_uniformity(samples: Array, sensitivity: float = 20.0) -> float:
    """Exact LibMOON smooth minimum-distance indicator (larger is better).

    LibMOON sums over the *ordered* off-diagonal distances, so every unordered
    pair occurs twice. The sum is deliberately not divided by the pair count;
    consequently this indicator can be negative. A stable log-sum-exp is used
    here without changing that registered definition.
    """
    points = _points(samples, "samples")
    if len(points) < 2:
        raise ValueError("smooth_uniformity requires at least two points")
    eta = float(sensitivity)
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError("sensitivity must be finite and positive")
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    off_diagonal = distances[~np.eye(len(points), dtype=bool)]
    scaled = -eta * off_diagonal
    maximum = float(np.max(scaled))
    log_sum_exp = maximum + float(np.log(np.sum(np.exp(scaled - maximum))))
    return float(-log_sum_exp / eta)


def hypervolume_2d_minimization(samples: Array, reference_point: Array) -> float:
    """Exact dominated hypervolume for two minimization objectives only."""
    points = _points(samples, "samples")
    reference = np.asarray(reference_point, dtype=float)
    if points.shape[1] != 2 or reference.shape != (2,) or not np.all(np.isfinite(reference)):
        raise ValueError("2-D samples and a finite two-dimensional reference point are required")
    eligible = points[np.all(points < reference, axis=1)]
    if len(eligible) == 0:
        return 0.0
    ordered = eligible[np.argsort(eligible[:, 0], kind="stable")]
    frontier: list[Array] = []
    best_second = np.inf
    for point in ordered:
        if point[1] < best_second:
            frontier.append(point)
            best_second = point[1]
    volume, previous_second = 0.0, float(reference[1])
    for first, second in frontier:
        volume += (reference[0] - first) * (previous_second - second)
        previous_second = float(second)
    return float(volume)
