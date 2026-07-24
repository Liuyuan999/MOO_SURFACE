"""Closed-form quadratic testbed (Example ex:quadratic / eq:quad_J in surface.tex).

f_m(x) = ||x - a_m||^2 with affinely independent anchors {a_m}. The scalarized minimizer is the
interior point x*(w) = A w, so the PF map and its surface-area density J are closed form:

    f_PF(w) = ( ||A w - a_j||^2 )_{j=1..M}
    J(w)    = 2^{M-1} sqrt( det( U^T G_A M_w G_A U ) ),
              G_A = A^T A,  M_w = M w w^T - w 1^T - 1 w^T + I,  U: orthonormal basis of {1^T u = 0}.

This gives exact ground truth for validating the surrogate, the inverse chart, the CVT, and the
geometry-explicit Rule (sampling weights with density proportional to J).
"""
from __future__ import annotations

import numpy as np


def simplex_tangent_basis(M: int) -> np.ndarray:
    """Orthonormal U (M x (M-1)) spanning {u in R^M : 1^T u = 0}."""
    # columns: Helmert-like contrasts, orthonormalized
    A = np.zeros((M, M - 1))
    for k in range(M - 1):
        A[: k + 1, k] = 1.0
        A[k + 1, k] = -(k + 1)
    Q, _ = np.linalg.qr(A)
    return Q[:, : M - 1]


class QuadraticTestbed:
    def __init__(self, anchors: np.ndarray):
        self.A = np.asarray(anchors, dtype=np.float64)   # (d, M)
        self.d, self.M = self.A.shape
        self.G_A = self.A.T @ self.A                      # (M, M)
        self.U = simplex_tangent_basis(self.M)            # (M, M-1)

    @classmethod
    def random(cls, M: int, d: int = None, seed: int = 0, scale: float = 1.0):
        if d is None:
            d = M                     # affinely independent needs M <= d+1
        rng = np.random.default_rng(seed)
        anchors = rng.standard_normal((d, M)) * scale
        return cls(anchors)

    # --- exact-geometry "surrogate" interface (Rule explicit): pass qt where a Surrogate is expected ---
    def __call__(self, Wq: np.ndarray) -> np.ndarray:
        return self.f_pf(np.atleast_2d(np.asarray(Wq, dtype=np.float64)))

    def eval1(self, w: np.ndarray) -> np.ndarray:
        return self.f_pf(np.asarray(w, dtype=np.float64))

    def x_star(self, w: np.ndarray) -> np.ndarray:
        return self.A @ np.asarray(w, dtype=np.float64)

    def f_pf(self, w: np.ndarray) -> np.ndarray:
        """f_PF(w) = (||A w - a_j||^2)_j, works on w (M,) or W (K,M)."""
        W = np.atleast_2d(np.asarray(w, dtype=np.float64))    # (K, M)
        X = W @ self.A.T                                       # (K, d), x*(w)
        # ||x - a_j||^2 = ||x||^2 - 2 x.a_j + ||a_j||^2
        xn = np.sum(X * X, axis=1, keepdims=True)              # (K,1)
        cross = X @ self.A                                     # (K, M)
        an = np.sum(self.A * self.A, axis=0, keepdims=True)    # (1, M)
        F = xn - 2.0 * cross + an
        return F[0] if np.ndim(w) == 1 else F

    def J(self, w: np.ndarray) -> float:
        """Closed-form surface-area density (eq:quad_J)."""
        w = np.asarray(w, dtype=np.float64)
        one = np.ones(self.M)
        Mw = self.M * np.outer(w, w) - np.outer(w, one) - np.outer(one, w) + np.eye(self.M)
        core = self.U.T @ self.G_A @ Mw @ self.G_A @ self.U    # (M-1, M-1)
        det = np.linalg.det(core)
        return float(2.0 ** (self.M - 1) * np.sqrt(max(det, 0.0)))

    def J_finite_diff(self, w: np.ndarray, eps: float = 1e-6) -> float:
        """Gram-determinant of the tangent-restricted differential by finite differences (check)."""
        w = np.asarray(w, dtype=np.float64)
        f0 = self.f_pf(w)
        D = np.zeros((self.M, self.M - 1))
        for k in range(self.M - 1):
            u = self.U[:, k]
            D[:, k] = (self.f_pf(w + eps * u) - f0) / eps
        return float(np.sqrt(max(np.linalg.det(D.T @ D), 0.0)))
