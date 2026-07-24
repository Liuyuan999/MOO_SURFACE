"""Cloud-based Lloyd constrained CVT with pinned extreme-solution vertices (Algorithm 1, Step 4-8).

Given a surrogate f_hat of the front and a dense cloud of surrogate-front points (the discrete
stand-in for the surface measure), one Lloyd step: (i) assigns each cloud point to its nearest
generator in objective space (restricted Voronoi cells); (ii) moves each *free* generator to the
constrained sigma-centroid of its cell -- the ambient cell mean projected back onto the front via
the least-squares inverse chart -- while the M vertices e_m stay pinned. Iterating equidistributes
the generators over the front (a constrained CVT), which is SURFACE's order-free uniform design.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .surrogate import Surrogate, inverse_chart, _project_simplex


def lloyd_cvt(
    surrogate: Surrogate,
    W_init: np.ndarray,
    vertex_idx,
    cloud_W: np.ndarray,
    cloud_weights: np.ndarray = None,
    n_iter: int = 40,
    omega: float = 1.0,
    tol: float = 1e-6,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Run the constrained Lloyd iteration.

    Parameters
    ----------
    W_init       : (N, M) initial generator weights, including the pinned vertices.
    vertex_idx   : indices into W_init that are pinned (the M extreme solutions).
    cloud_W      : (Ncloud, M) weights whose surrogate images tile the front (the sigma cloud).
    cloud_weights: (Ncloud,) per-point surface-measure weights (~ J). If None, uniform -- but then
                   the CVT targets the pushforward-of-uniform-weight density, not the front area.
                   Pass J-weights to target genuine front-area (sigma) uniformity.

    Returns (W_final, F_final = surrogate(W_final), info).
    """
    W = np.array(W_init, dtype=np.float64)
    N, M = W.shape
    pinned = np.zeros(N, dtype=bool)
    pinned[list(vertex_idx)] = True
    cloud = surrogate(cloud_W)                     # (Ncloud, M) front point cloud
    if cloud_weights is None:
        cw = np.ones(cloud.shape[0])
    else:
        cw = np.asarray(cloud_weights, dtype=np.float64)
    cw = cw / cw.sum()                             # normalized surface measure sigma/sigma(F)
    residuals, R_hist, Q_hist, W_hist = [], [], [], []

    for it in range(n_iter):
        F = surrogate(W)                           # (N, M) generators on the (surrogate) front
        # assign cloud -> nearest generator (objective space) => restricted Voronoi cells
        d2 = np.sum((cloud[:, None, :] - F[None, :, :]) ** 2, axis=2)   # (Ncloud, N)
        owner = np.argmin(d2, axis=1)
        # quantization energy Q_t on the front the iteration operates on (eq:quantization, normalized)
        Q_t = float(np.sum(cw * d2[np.arange(len(cloud)), owner]))
        move = 0.0
        sq_resid = 0.0                             # sum_i sigma(V_i) ||f_i - fbar_i||^2  (cor:residual)
        W_new = W.copy()
        for i in range(N):
            if pinned[i]:
                continue
            mask = owner == i
            if not np.any(mask):
                continue                            # empty cell: leave generator in place
            m_i = float(cw[mask].sum())             # sigma(V_i)
            centroid_ambient = np.average(cloud[mask], axis=0, weights=cw[mask])  # constrained sigma-centroid
            w_new = inverse_chart(surrogate, centroid_ambient, w0=W[i])
            fbar_i = surrogate.eval1(w_new)         # centroid projected onto the front
            sq_resid += m_i * float(np.sum((F[i] - fbar_i) ** 2))
            w_relaxed = _project_simplex((1.0 - omega) * W[i] + omega * w_new)
            move = max(move, float(np.linalg.norm(w_relaxed - W[i])))
            W_new[i] = w_relaxed
        R_t = float(np.sqrt(sq_resid))              # centroidal residual (floor-free, -> 0 at a CVT)
        residuals.append(move); R_hist.append(R_t); Q_hist.append(Q_t); W_hist.append(W.copy())
        W = W_new
        if verbose:
            print(f"  lloyd it {it}: R_t {R_t:.3e}  Q_t {Q_t:.3e}  move {move:.3e}", flush=True)
        if move < tol:
            break

    return W, surrogate(W), {"iters": it + 1, "residuals": residuals,
                             "R_t": R_hist, "Q_t": Q_hist, "W_hist": W_hist}


def init_generators(vertices_W: np.ndarray, n_free: int, seed: int = 0) -> Tuple[np.ndarray, list]:
    """Build an initial generator set = pinned vertices + n_free interior weights (Dirichlet)."""
    M = vertices_W.shape[1]
    rng = np.random.default_rng(seed)
    free = rng.dirichlet(np.ones(M), size=n_free)
    W0 = np.vstack([vertices_W, free])
    vertex_idx = list(range(len(vertices_W)))
    return W0, vertex_idx
