"""Weight->PF surrogate f_hat and the simplex-constrained least-squares inverse chart.

Step 2 of Algorithm 1 fits a differentiable surrogate f_hat_PF: Delta_M -> R^M to sparse probe
pairs; the inverse chart (Step 8, eq:least_squares_inverse) recovers a weight from a target front
point by solving  w_hat = argmin_{w in Delta_M} ||f_hat(w) - target||^2, one target at a time.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize


class Surrogate:
    """f_hat_PF fit from probe pairs (W, Y). RBF (default) or piecewise-linear."""

    def __init__(self, W: np.ndarray, Y: np.ndarray, kind: str = "rbf",
                 smoothing: float = 0.0, kernel: str = "thin_plate_spline"):
        self.W = np.atleast_2d(np.asarray(W, dtype=np.float64))
        self.Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
        self.M = self.W.shape[1]
        self.kind = kind
        # The simplex is (M-1)-dimensional in R^M (sum w = 1), which makes the RBF polynomial
        # monomials rank-deficient; fit in the first M-1 barycentric coordinates instead.
        Wr = self.W[:, : self.M - 1]
        if kind == "rbf":
            self._f = RBFInterpolator(Wr, self.Y, smoothing=smoothing, kernel=kernel)
        elif kind == "linear":
            if self.M == 2:                       # reduced coords are 1-D -> piecewise-linear interp
                order = np.argsort(Wr.ravel())
                self._x = Wr.ravel()[order]
                self._y = self.Y[order]
            else:
                from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
                self._lin = LinearNDInterpolator(Wr, self.Y)
                self._near = NearestNDInterpolator(Wr, self.Y)
        else:
            raise ValueError(f"unknown surrogate kind {kind!r}")

    def __call__(self, Wq: np.ndarray) -> np.ndarray:
        Wq = np.atleast_2d(np.asarray(Wq, dtype=np.float64))
        Wr = Wq[:, : self.M - 1]
        if self.kind == "rbf":
            out = self._f(Wr)
        elif self.M == 2:
            xq = Wr.ravel()
            out = np.stack([np.interp(xq, self._x, self._y[:, j])
                            for j in range(self._y.shape[1])], axis=1)
        else:
            out = self._lin(Wr)
            bad = np.isnan(out).any(axis=1)
            if bad.any():
                out[bad] = self._near(Wr[bad])
        return out

    def eval1(self, w: np.ndarray) -> np.ndarray:
        return self.__call__(np.atleast_2d(w))[0]


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - css / ind > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def inverse_chart(surrogate: Surrogate, target: np.ndarray,
                  w0: Optional[np.ndarray] = None) -> np.ndarray:
    """w_hat = argmin_{w in Delta_M} ||surrogate(w) - target||^2 (SLSQP on the simplex)."""
    target = np.asarray(target, dtype=np.float64)
    M = surrogate.M
    if w0 is None:
        w0 = np.full(M, 1.0 / M)
    w0 = _project_simplex(np.asarray(w0, dtype=np.float64))

    def obj(w):
        d = surrogate.eval1(w) - target
        return float(d @ d)

    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    bounds = [(0.0, 1.0)] * M
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-12})
    w = _project_simplex(res.x)
    return w


def estimate_J(surrogate: Surrogate, w: np.ndarray, U: np.ndarray, eps: float = 1e-4) -> float:
    """Finite-difference surface-area density from the surrogate differential on the tangent U."""
    return float(estimate_J_batch(surrogate, np.atleast_2d(w), U, eps)[0])


def estimate_J_batch(surrogate: Surrogate, W: np.ndarray, U: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Vectorized surface-area density J(w) for all rows of W (M batch surrogate evals, batched det)."""
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    M = surrogate.M
    f0 = surrogate(W)                                   # (K, M)
    D = np.empty((W.shape[0], M, M - 1))                # tangent-restricted differential per point
    for k in range(M - 1):
        D[:, :, k] = (surrogate(W + eps * U[:, k]) - f0) / eps
    G = np.einsum("kim,kin->kmn", D, D)                 # (K, M-1, M-1) Gram matrices
    return np.sqrt(np.clip(np.linalg.det(G), 0.0, None))
