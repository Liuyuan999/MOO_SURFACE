"""Baseline weight designs: uniform-weight sampling and the Das-Dennis O(N^{M-1}) grid."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def uniform_weights(N: int, M: int, method: str = "random", seed: int = 0) -> np.ndarray:
    """The naive baseline: weights spread uniformly in *weight* space (clusters in objective space)."""
    if method == "random":
        rng = np.random.default_rng(seed)
        return rng.dirichlet(np.ones(M), size=N)
    if method == "das-dennis":
        W, _ = das_dennis_for_budget(M, N)
        return W
    raise ValueError(method)


def das_dennis(M: int, n_partitions: int) -> np.ndarray:
    """Das-Dennis simplex lattice via pymoo; count = C(n_partitions+M-1, M-1)."""
    from pymoo.util.ref_dirs import get_reference_directions

    return np.asarray(get_reference_directions("das-dennis", M, n_partitions=n_partitions),
                      dtype=np.float64)


def _dd_count(M: int, p: int) -> int:
    from math import comb
    return comb(p + M - 1, M - 1)


def das_dennis_for_budget(M: int, target_N: int) -> Tuple[np.ndarray, int]:
    """Smallest Das-Dennis grid with at least `target_N` points (the O(N^{M-1}) grid baseline)."""
    p = 1
    while _dd_count(M, p) < target_N:
        p += 1
    return das_dennis(M, p), p


def grid_resolutions(M: int, max_points: int) -> list:
    """A ~geometrically-spaced ladder of Das-Dennis grids (p, count, weights) up to ~max_points,
    for the cost-vs-uniformity curve (coarse rungs keep the total solve budget small)."""
    out = []
    p, last_c = 1, 0
    while True:
        c = _dd_count(M, p)
        if c > max_points and out:
            break
        if not out or c >= 1.4 * last_c:          # geometric spacing between rungs
            out.append((p, c, das_dennis(M, p)))
            last_c = c
        if c > max_points:
            break
        p += 1
    return out
