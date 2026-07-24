"""Theory-validation experiments on the closed-form quadratic testbed (exact ground truth).

Testifies SURFACE's convergence claims, mirroring the 2-objective SURF convergence figures:
  1. convergence_curves : R_t and E_t per iteration, EXACT geometry vs RBF surrogate.
       exact  (Rule explicit)  -> R_t -> 0 and E_t -> 0  (no floor)        [thm:surface, cor:residual]
       surrogate (Rule general)-> R_t -> 0, E_t -> reconstruction floor    [thm:surface, cor:residual]
  2. floor_vs_N : reconstruction floor E_inf with probe density h_d ~ N^{-1/(M-1)},
                  plotted vs N against the N^{-2/(M-1)} reference.          [thm:surface, rem:tightness]
  3. equidistribution : cv_nn / CV_vol of the exact CVT vs N (-> 0).        [prop:equidistribution]
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import baselines, cvt, metrics
from .quadratic import QuadraticTestbed
from .surrogate import Surrogate

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")


def _rs(n, M, seed):
    return np.random.default_rng(seed).dirichlet(np.ones(M), size=n)


def _exact_cloud(qt, cloud_W):
    ex = qt.f_pf(cloud_W)
    Jw = np.clip(np.array([qt.J(w) for w in cloud_W]), 1e-12, None)
    return ex, Jw


def _Q_true(qt, W, ex_cloud, Jwn):
    """True quantization energy of generators W against the exact front (eq:quantization)."""
    F = qt.f_pf(W)
    d2 = np.sum((ex_cloud[:, None, :] - F[None, :, :]) ** 2, axis=2)
    return float(np.sum(Jwn * d2.min(axis=1)))


def convergence_curves(M=3, N=28, seed=1):
    qt = QuadraticTestbed.random(M=M, d=M, seed=seed)
    cloudW = np.vstack([np.eye(M), _rs(800, M, 1)])
    ex_cloud, Jw = _exact_cloud(qt, cloudW)
    Jwn = Jw / Jw.sum()
    W0, vidx = cvt.init_generators(np.eye(M), N - M, seed=0)

    Wex, _, iex = cvt.lloyd_cvt(qt, W0, vidx, cloudW, cloud_weights=Jw, n_iter=80, tol=1e-10)
    Qstar = _Q_true(qt, Wex, ex_cloud, Jwn)
    E_exact = [_Q_true(qt, W, ex_cloud, Jwn) - Qstar for W in iex["W_hist"]]

    Wp = np.unique(np.round(np.vstack([np.eye(M), baselines.das_dennis(M, 5)]), 9), axis=0)
    sur = Surrogate(Wp, qt.f_pf(Wp), "rbf")
    _, _, isu = cvt.lloyd_cvt(sur, W0, vidx, cloudW, cloud_weights=Jw, n_iter=80, tol=1e-10)
    E_surr = [_Q_true(qt, W, ex_cloud, Jwn) - Qstar for W in isu["W_hist"]]

    return dict(M=M, N=N, Qstar=Qstar,
                R_exact=iex["R_t"], E_exact=E_exact,
                R_surr=isu["R_t"], E_surr=E_surr)


def floor_vs_N(M, seed=1, Ns=None):
    """Reconstruction floor's SOURCE: the r=2 (piecewise-linear / chord) surrogate geometry error
    ||fhat - f_PF||_sup vs N, with probe density h_d ~ N^{-1/(M-1)}. The floor is O(this) (Lemma
    surrogate), so it tracks the N^{-2/(M-1)} reference (M=2 -> N^{-2}, matching the 2-obj figure)."""
    if Ns is None:
        Ns = [10, 16, 24, 36, 54, 80, 120, 180] if M == 2 else [10, 20, 35, 60, 100, 160, 250]
    qt = QuadraticTestbed.random(M=M, d=M, seed=seed)
    Wt = _rs(500, M, seed + 2)
    ftrue = qt.f_pf(Wt)
    rows = []
    for N in Ns:
        Wp, _p = baselines.das_dennis_for_budget(M, N)
        Wp = np.unique(np.round(np.vstack([np.eye(M), Wp]), 9), axis=0)
        d2 = np.sum((Wt[:, None, :] - Wp[None, :, :]) ** 2, axis=2)
        h_d = float(np.sqrt(d2.min(axis=1).max()))
        sur = Surrogate(Wp, qt.f_pf(Wp), "linear")          # r=2 piecewise-flat (chord) baseline
        err = float(np.max(np.linalg.norm(sur(Wt) - ftrue, axis=1)))
        rows.append(dict(N=int(N), n_probe=int(len(Wp)), h_d=h_d, floor=err))
        print(f"  [floor M={M}] N={N:4d} probes={len(Wp):4d}  h_d={h_d:.4f}  recon_err={err:.4e}")
    return dict(M=M, rate=2.0 / (M - 1), rows=rows)


def _cell_mass_cv(front, W, ex_cloud, Jwn):
    """CV of the Voronoi cell surface-masses sigma(V_i) -- the direct equidistribution signal
    (equal-area cells <=> CV -> 0, prop:equidistribution)."""
    F = front(W)
    d2 = np.sum((ex_cloud[:, None, :] - F[None, :, :]) ** 2, axis=2)
    owner = d2.argmin(axis=1)
    masses = np.array([Jwn[owner == i].sum() for i in range(len(F))])
    masses = masses[masses > 1e-12]
    return float(masses.std() / masses.mean())


def _best_cvt(front, N, cloudW, Jw, ex_cloud, Jwn, restarts, seed0):
    """Run Lloyd from `restarts` random inits; return the lowest-(true)-energy design (approx the
    energy-minimal CVT that prop:equidistribution is about; single-init Lloyd only finds a critical one)."""
    qt = front
    M = cloudW.shape[1]
    best_W, best_Q = None, np.inf
    for k in range(restarts):
        W0, vidx = cvt.init_generators(np.eye(M), N - M, seed=seed0 + k)
        W, _, _ = cvt.lloyd_cvt(front, W0, vidx, cloudW, cloud_weights=Jw, n_iter=80, tol=1e-10)
        Q = _Q_true(qt, W, ex_cloud, Jwn)
        if Q < best_Q:
            best_Q, best_W = Q, W
    return best_W


def equidistribution(M, seed=1, Ns=None, restarts=10):
    """cv_nn / CV_vol of the exact CVT vs N. Single-init Lloyd degrades (worse local minima as N grows,
    the paper's Lloyd-global-convergence caveat); best-of-restarts approaches the energy-minimal CVT and
    equidistributes (prop:equidistribution)."""
    if Ns is None:
        Ns = [8, 14, 22, 34, 50, 72, 100]
    qt = QuadraticTestbed.random(M=M, d=M, seed=seed)
    cloudW = np.vstack([np.eye(M), _rs(1500, M, 2)])
    ex_cloud, Jw = _exact_cloud(qt, cloudW)
    Jwn = Jw / Jw.sum()
    rows = []
    for N in Ns:
        W0, vidx = cvt.init_generators(np.eye(M), N - M, seed=0)
        Wsingle, _, _ = cvt.lloyd_cvt(qt, W0, vidx, cloudW, cloud_weights=Jw, n_iter=80, tol=1e-10)
        Wbest = _best_cvt(qt, N, cloudW, Jw, ex_cloud, Jwn, restarts, seed0=100)
        rows.append(dict(N=int(N),
                         cvmass_single=_cell_mass_cv(qt, Wsingle, ex_cloud, Jwn),
                         cvmass_best=_cell_mass_cv(qt, Wbest, ex_cloud, Jwn)))
        print(f"  [equidist M={M}] N={N:4d}  cell-mass CV  single={rows[-1]['cvmass_single']:.3f}  "
              f"best={rows[-1]['cvmass_best']:.3f}")
    return dict(M=M, restarts=restarts, rows=rows)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    print("### convergence curves (M=3, exact vs surrogate)")
    conv = convergence_curves(M=3, N=28, seed=1)
    print(f"  exact  E_inf={conv['E_exact'][-1]:.2e}  R_inf={conv['R_exact'][-1]:.2e}")
    print(f"  surrog E_inf={conv['E_surr'][-1]:.2e}  R_inf={conv['R_surr'][-1]:.2e}")
    print("### floor vs N")
    floors = {f"M{M}": floor_vs_N(M, seed=1) for M in (2, 3)}
    print("### equidistribution")
    equi = {f"M{M}": equidistribution(M, seed=1) for M in (2, 3)}
    json.dump({"convergence": conv, "floor": floors, "equidistribution": equi},
              open(os.path.join(RESULTS, "theory.json"), "w"), indent=2)
    print("wrote results/theory.json")


if __name__ == "__main__":
    main()
