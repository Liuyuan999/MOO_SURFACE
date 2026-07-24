"""Coverage / uniformity metrics.

Headline (SURFACE's own): CV_vol (coefficient of variation of the (M-1)-volumes of a triangulation
of the design) and the mesh ratio gamma_mesh = h/q. Plus hypervolume, IGD, and the expected-utility
metric (EUM) for quality context. All objectives are treated as *maximization* (MORL returns).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


# --------------------------------------------------------------------------- #
def _simplex_volume(verts: np.ndarray) -> float:
    """(k)-volume of a simplex with k+1 vertices in R^M (k = verts.shape[0]-1)."""
    E = (verts[1:] - verts[0]).T                    # (M, k)
    G = E.T @ E
    from math import factorial
    k = verts.shape[0] - 1
    return float(np.sqrt(max(np.linalg.det(G), 0.0)) / factorial(k))


def cv_vol(F: np.ndarray) -> float:
    """Coefficient of variation of the (M-1)-simplex volumes of a triangulation of the design F.

    M=2: consecutive segment lengths along the curve (SURF's spacing CV). M>=3: PCA to (M-1) dims,
    Delaunay, and each simplex's (M-1)-volume measured with the original M-dim coordinates.
    """
    F = np.asarray(F, dtype=np.float64)
    N, M = F.shape
    if N < M + 1:
        return float("nan")
    if M == 2:
        order = np.argsort(F[:, 0] - F[:, 1])       # monotone along the 2-obj front
        Fs = F[order]
        seg = np.linalg.norm(np.diff(Fs, axis=0), axis=1)
        m = seg.mean()
        return float(seg.std() / m) if m > 0 else float("nan")
    # project to (M-1) via PCA, triangulate, measure volumes with original coords
    from scipy.spatial import Delaunay
    C = F - F.mean(0)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    P = C @ Vt[: M - 1].T                            # (N, M-1)
    try:
        tri = Delaunay(P)
    except Exception:
        return float("nan")
    vols = np.array([_simplex_volume(F[s]) for s in tri.simplices])
    vols = vols[vols > 1e-14]
    if len(vols) == 0:
        return float("nan")
    return float(vols.std() / vols.mean())


def cv_nn(F: np.ndarray) -> float:
    """Coefficient of variation of nearest-neighbor distances (robust uniformity signal, any M).

    Complements CV_vol: a triangulation's volume-CV degrades in high dimension (sliver simplices),
    whereas nearest-neighbor spacing stays meaningful. 0 = perfectly regular spacing.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.shape[0] < 2:
        return float("nan")
    dd = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(dd, np.inf)
    nn = np.sqrt(dd.min(axis=1))
    m = nn.mean()
    return float(nn.std() / m) if m > 0 else float("nan")


def mesh_ratio(F: np.ndarray, reference: np.ndarray) -> Tuple[float, float, float]:
    """gamma_mesh = h/q with fill distance h (sup over reference of nearest design pt) and separation q."""
    F = np.asarray(F, dtype=np.float64)
    R = np.asarray(reference, dtype=np.float64)
    d2 = np.sum((R[:, None, :] - F[None, :, :]) ** 2, axis=2)
    h = float(np.sqrt(d2.min(axis=1).max()))
    dd = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(dd, np.inf)
    q = float(np.sqrt(dd.min()))
    return (h / q if q > 0 else float("inf")), h, q


def igd(reference: np.ndarray, F: np.ndarray) -> float:
    """Inverted generational distance: mean over reference of nearest-design distance (lower better)."""
    R = np.asarray(reference, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    d2 = np.sum((R[:, None, :] - F[None, :, :]) ** 2, axis=2)
    return float(np.sqrt(d2.min(axis=1)).mean())


def hypervolume(F: np.ndarray, ref_point: np.ndarray) -> float:
    """Hypervolume dominated by design F w.r.t. ref_point, objectives *maximized* (higher better)."""
    F = np.asarray(F, dtype=np.float64)
    ref = np.asarray(ref_point, dtype=np.float64)
    try:
        from pymoo.indicators.hv import HV
        ind = HV(ref_point=-ref)         # pymoo minimizes -> negate
        return float(ind(-F))
    except Exception:
        return float("nan")


def eum(F: np.ndarray, weights: np.ndarray) -> float:
    """Expected utility metric: mean over a weight set of max_i (w . f_i) (higher better)."""
    F = np.asarray(F, dtype=np.float64)
    W = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    return float(np.mean(np.max(W @ F.T, axis=1)))


def default_ref_point(front: np.ndarray, pad: float = 0.05) -> np.ndarray:
    """A nadir-ish reference point below the front (for maximization HV)."""
    front = np.asarray(front, dtype=np.float64)
    lo = front.min(0)
    span = np.maximum(front.max(0) - lo, 1e-9)
    return lo - pad * span
