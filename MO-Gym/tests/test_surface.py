"""Verification tests. Run with:  ../../.venv/bin/python -m pytest tests -q   (or run this file directly)."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from surface import baselines, cvt, envs, metrics          # noqa: E402
from surface import soft_solver as ss                        # noqa: E402
from surface.mdp import enumerate_mdp                         # noqa: E402
from surface.quadratic import QuadraticTestbed                # noqa: E402
from surface.surrogate import Surrogate                       # noqa: E402


def test_bandit_closed_form():
    """Single-state one-step MDP: soft policy = softmax(w.R / beta); f_PF = pi @ R (surf_arxiv_knot)."""
    rng = np.random.default_rng(0)
    A, M, beta = 4, 3, 0.3
    R = rng.standard_normal((A, M))

    def step(_s, a):
        return [(1.0, None, R[a], True)]     # one step to the sink

    mdp = enumerate_mdp((0,), A, M, step, gamma=0.9, name="bandit")
    w = rng.dirichlet(np.ones(M))
    _, _, pi = ss.soft_value_iteration(mdp, w, beta)
    logits = (R @ w) / beta
    pi_star = np.exp(logits - logits.max()); pi_star /= pi_star.sum()
    assert np.allclose(pi[mdp.start], pi_star, atol=1e-6), "soft policy != softmax(w.R/beta)"
    fw = ss.f_pf(mdp, w, beta)
    assert np.allclose(fw, pi_star @ R, atol=1e-6), "f_PF != pi @ R"
    print("OK bandit closed form")


def test_quad_J_matches_finite_diff():
    """eq:quad_J closed form == finite-difference Gram determinant."""
    for M in (2, 3, 4):
        qt = QuadraticTestbed.random(M=M, d=M, seed=M)
        rng = np.random.default_rng(M)
        for _ in range(5):
            w = rng.dirichlet(np.ones(M))
            assert abs(qt.J(w) - qt.J_finite_diff(w)) < 1e-4 * max(qt.J(w), 1.0)
    print("OK eq:quad_J vs finite difference")


def test_quadratic_surface_beats_uniform():
    """On the closed-form testbed, SURFACE gives lower CV_vol and finite mesh ratio vs uniform."""
    M = 3
    qt = QuadraticTestbed.random(M=M, d=M, seed=1)
    solve = qt.f_pf
    Wp = np.unique(np.round(np.vstack([np.eye(M), baselines.das_dennis(M, 6)]), 9), axis=0)
    sur = Surrogate(Wp, solve(Wp), kind="rbf")
    N = 28
    W0, vidx = cvt.init_generators(np.eye(M), n_free=N - M, seed=0)
    cloud = np.vstack([np.eye(M), np.random.default_rng(1).dirichlet(np.ones(M), 500)])
    Wc, _, _ = cvt.lloyd_cvt(sur, W0, vidx, cloud, n_iter=50)
    Fs = solve(Wc)
    Fu = np.vstack([np.eye(M), baselines.uniform_weights(N - M, M, "das-dennis", 0)])
    Fu = solve(Fu)
    ref = solve(baselines.das_dennis(M, 30))
    assert metrics.cv_vol(Fs) < metrics.cv_vol(Fu), "SURFACE CV_vol not lower"
    assert metrics.mesh_ratio(Fs, ref)[1] <= metrics.mesh_ratio(Fu, ref)[1], "SURFACE fill not lower"
    print("OK quadratic: SURFACE beats uniform")


def test_dst_extremes_match_shipped_pf():
    """M=2 sanity: extreme-weight KL probes reach the (discounted) shipped PF range."""
    spec = envs.get_spec("deep-sea-treasure")
    mdp = spec.build()
    pf = np.array(spec.shipped_pf(spec.gamma))
    f_treasure = ss.f_pf(mdp, np.array([1.0 - 1e-6, 1e-6]), beta=0.2)   # maximize treasure
    assert f_treasure[0] > 0.9 * pf[:, 0].max(), "did not approach max discounted treasure"
    print("OK DST extreme weight reaches shipped PF")


def test_mdp_row_stochastic():
    """Every action's transition matrix is row-stochastic (built-in assert would already fire)."""
    for key in ("resource-gathering", "deep-sea-treasure", "fruit-tree"):
        mdp = envs.get_spec(key).build()
        for a in range(mdp.A):
            assert np.allclose(np.asarray(mdp.P[a].sum(1)).ravel(), 1.0)
    print("OK MDP row-stochastic")


def test_convergence_exact_floorfree():
    """Deterministic (exact-geometry) case: the CVT residual R_t and energy gap E_t both vanish
    with NO floor (Cor. residual + Thm., Rule explicit). The surrogate-induced floor is env/seed
    dependent and small (RBF is high-order), so it is demonstrated in the figure, not asserted here."""
    from surface import theory
    c = theory.convergence_curves(M=3, N=24, seed=2)
    assert c["R_exact"][-1] < 1e-6, "exact centroidal residual R_t did not vanish"
    assert abs(c["E_exact"][-1]) < 1e-8, "exact energy gap E_t did not vanish (should be floor-free)"
    print("OK convergence: exact geometry is floor-free (R_t -> 0 and E_t -> 0)")


if __name__ == "__main__":
    test_bandit_closed_form()
    test_quad_J_matches_finite_diff()
    test_quadratic_surface_beats_uniform()
    test_dst_extremes_match_shipped_pf()
    test_mdp_row_stochastic()
    test_convergence_exact_floorfree()
    print("\nall tests passed")
