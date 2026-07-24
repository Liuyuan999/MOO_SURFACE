"""SURFACE experiment driver: KL-regularized MORL grid-worlds + closed-form quadratic validation.

For each environment we (1) build the exact tabular MDP, (2) use KL-regularized soft value iteration
as the probe f_PF(w), (3) fit a surrogate from a sparse probe design and lay out a constrained CVT
(SURFACE, O(N) probes), and compare uniform coverage against uniform-weight sampling and the
Das-Dennis O(N^{M-1}) grid. Outputs JSON (metrics) + npz (arrays) per env under results/.

Usage:
    python run_experiment.py --envs fruit-tree resource-gathering four-room deep-sea-treasure
    python run_experiment.py --quick        # smaller sizes for a fast smoke run
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from surface import baselines, cvt, envs, metrics
from surface import soft_solver as ss
from surface.quadratic import QuadraticTestbed, simplex_tangent_basis
from surface.surrogate import Surrogate, inverse_chart, estimate_J, estimate_J_batch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# per-env config: beta chosen for a smooth front (scaled to reward magnitude), + a beta sweep
CONFIG = {
    # cloud is surrogate-evaluated (no solves), so keep it dense (>~100 pts/cell) for clean CVTs
    "fruit-tree":        dict(N=48, beta=4.0,  betas=[1.0, 2.0, 4.0, 8.0, 16.0],
                              probe_p=3, cloud_n=5000, ref_n=800, grid_max=800),
    "resource-gathering":dict(N=28, beta=0.05, betas=[0.01, 0.03, 0.05, 0.1, 0.3],
                              probe_p=6, cloud_n=4000, ref_n=496, grid_max=496),
    "four-room":         dict(N=28, beta=0.2,  betas=[0.05, 0.1, 0.2, 0.4, 0.8],
                              probe_p=6, cloud_n=4000, ref_n=210, grid_max=120),
    "deep-sea-treasure": dict(N=15, beta=2.0,  betas=[0.5, 1.0, 2.0, 4.0, 8.0],
                              probe_p=8, cloud_n=4000, ref_n=201, grid_max=201),
}


def _random_simplex(n, M, seed):
    return np.random.default_rng(seed).dirichlet(np.ones(M), size=n)


def interior_weights(n, M, seed, margin=0.1):
    """Weights on a compact interior subset K (bounded away from the simplex boundary by margin/M)."""
    d = np.random.default_rng(seed).dirichlet(np.ones(M), size=n)
    return (1.0 - margin) * d + margin / M


def j_weights(sur, cloud_W, M):
    """Surface-measure weights ~ J(w) for a cloud, from the surrogate differential (vectorized)."""
    U = simplex_tangent_basis(M)
    return np.clip(estimate_J_batch(sur, cloud_W, U), 1e-12, None)


def run_surface(mdp, solve, spec, N, beta, cfg, seed=0):
    """SURFACE (Rule general): probe -> surrogate -> J-weighted cloud -> Lloyd CVT -> exact re-solve."""
    M = spec.M
    vertsW = np.eye(M)
    # sparse probe design (O(N)) + the M vertices
    Wp = np.vstack([vertsW, baselines.das_dennis(M, cfg["probe_p"])])
    Wp = np.unique(np.round(Wp, 9), axis=0)
    Yp = solve(Wp)
    sur = Surrogate(Wp, Yp, kind="rbf")
    # sigma cloud (front-area weighted) + init generators (pinned vertices + free)
    cloud_W = np.vstack([vertsW, _random_simplex(cfg["cloud_n"], M, seed + 1)])
    cw = j_weights(sur, cloud_W, M)
    W0, vidx = cvt.init_generators(vertsW, n_free=N - M, seed=seed)
    Wc, Fc_sur, info = cvt.lloyd_cvt(sur, W0, vidx, cloud_W, cloud_weights=cw,
                                     n_iter=60, omega=1.0)
    F = solve(Wc)                                # Step 11: exact solve at converged weights
    return dict(W=Wc, F=F, F_surrogate=Fc_sur, surrogate=sur, probes=Wp, lloyd=info["iters"])


def eval_design(F, ref, weights_eum, ref_point):
    mr = metrics.mesh_ratio(F, ref)
    return dict(
        cv_vol=metrics.cv_vol(F),
        cv_nn=metrics.cv_nn(F),
        mesh=mr[0],
        fill=mr[1],
        igd=metrics.igd(ref, F),
        hv=metrics.hypervolume(F, ref_point),
        eum=metrics.eum(F, weights_eum),
    )


def run_env(key, cfg, quick=False, seed=0):
    spec = envs.get_spec(key)
    M = spec.M
    c = dict(CONFIG[key])
    if quick:
        c["ref_n"] = min(c["ref_n"], 120)
        c["cloud_n"] = min(c["cloud_n"], 250)
        c["grid_max"] = min(c["grid_max"], 60)
    beta = c["beta"]
    print(f"\n### {spec.display}  (M={M}, gamma={spec.gamma}, beta={beta})")
    t0 = time.time()
    mdp = spec.build()
    print(f"  MDP: {mdp.n} states, built in {time.time()-t0:.1f}s")

    def solve(W):
        return ss.sweep(mdp, W, beta)

    # dense reference front (smooth KL manifold) for coverage metrics
    ref_W = np.vstack([np.eye(M), _random_simplex(c["ref_n"], M, seed + 7)])
    t = time.time(); ref = solve(ref_W); print(f"  reference front: {len(ref)} pts in {time.time()-t:.1f}s")
    ref_point = metrics.default_ref_point(ref)
    eum_W = baselines.das_dennis(M, 6 if M <= 3 else 3)

    N = c["N"]
    out = {"env": key, "display": spec.display, "M": M, "gamma": spec.gamma, "beta": beta, "N": N}
    arrays = {"ref_F": ref}

    # --- methods ---
    t = time.time()
    surf = run_surface(mdp, solve, spec, N, beta, c, seed=seed)
    print(f"  SURFACE: {N} design pts, Lloyd {surf['lloyd']} iters, {time.time()-t:.1f}s")
    Wuni = np.vstack([np.eye(M), baselines.uniform_weights(N - M, M, "das-dennis", seed)])
    Funi = solve(Wuni)

    out["methods"] = {
        "surface": eval_design(surf["F"], ref, eum_W, ref_point),
        "uniform": eval_design(Funi, ref, eum_W, ref_point),
    }
    arrays["surface_F"] = surf["F"]; arrays["surface_W"] = surf["W"]
    arrays["uniform_F"] = Funi;      arrays["uniform_W"] = Wuni

    # surrogate / inverse-chart accuracy (Lemma surrogate)
    Wt = _random_simplex(200, M, seed + 3)
    sur = surf["surrogate"]
    out["surrogate_sup_err"] = float(np.max(np.linalg.norm(sur(Wt) - solve(Wt), axis=1)))
    inv = np.mean([np.linalg.norm(inverse_chart(sur, f, np.full(M, 1/M)) - w)
                   for w, f in zip(Wt[:25], solve(Wt[:25]))])
    out["inverse_chart_err"] = float(inv)

    # --- cost-vs-uniformity ladder (grid needs O(N^{M-1}) to match SURFACE at N) ---
    ladder = []
    for p, cnt, Wg in baselines.grid_resolutions(M, c["grid_max"]):
        Fg = solve(Wg)
        ladder.append(dict(p=p, n=int(cnt), cv_vol=metrics.cv_vol(Fg),
                           mesh=metrics.mesh_ratio(Fg, ref)[0], igd=metrics.igd(ref, Fg)))
    out["grid_ladder"] = ladder
    out["surface_point"] = dict(n=N, **out["methods"]["surface"])

    # --- beta sweep: assumptions hold for beta>0 (J bounded away from 0); front contracts ---
    sweep = []
    for b in c["betas"]:
        Wpb = np.unique(np.round(np.vstack([np.eye(M), baselines.das_dennis(M, c["probe_p"])]), 9), axis=0)
        surb = Surrogate(Wpb, ss.sweep(mdp, Wpb, b), kind="rbf")   # solve at THIS beta, not the default
        # estimate J on a compact INTERIOR subset (paper's K), where non-degeneracy J>0 is claimed
        cW = interior_weights(min(c["cloud_n"], 400), M, seed + 5, margin=0.1)
        Jw = j_weights(surb, cW, M)
        Fb = surb(cW)
        extent = float(np.linalg.norm(Fb.max(0) - Fb.min(0)))       # front bbox diagonal
        sweep.append(dict(beta=float(b), J_min=float(Jw.min()), J_max=float(Jw.max()),
                          J_ratio=float(Jw.max() / max(Jw.min(), 1e-12)), front_extent=extent))
    out["beta_sweep"] = sweep

    # shipped true PF (context)
    if spec.shipped_pf is not None:
        try:
            arrays["shipped_pf"] = np.array(spec.shipped_pf(spec.gamma))
        except Exception as e:
            print(f"  (shipped PF unavailable: {e})")

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{key}.json"), "w") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(os.path.join(RESULTS, f"{key}.npz"), **arrays)
    print(f"  metrics: SURFACE {out['methods']['surface']}")
    print(f"           uniform {out['methods']['uniform']}")
    return out


def run_quadratic_validation(seed=0):
    """Closed-form testbed: surrogate & inverse-chart error vs probe fill distance (Lemma surrogate)."""
    print("\n### Quadratic testbed (M=3): surrogate error vs fill distance")
    M = 3
    qt = QuadraticTestbed.random(M=M, d=M, seed=1)
    solve = qt.f_pf
    Wt = _random_simplex(300, M, seed + 2)
    rows = []
    for p in [2, 3, 4, 6, 9, 14]:
        Wp = np.unique(np.round(np.vstack([np.eye(M), baselines.das_dennis(M, p)]), 9), axis=0)
        sur = Surrogate(Wp, solve(Wp), kind="rbf")
        # fill distance of the probe design (max over test of nearest probe, weight space)
        d2 = np.sum((Wt[:, None, :] - Wp[None, :, :]) ** 2, axis=2)
        h_d = float(np.sqrt(d2.min(axis=1).max()))
        sup_err = float(np.max(np.linalg.norm(sur(Wt) - solve(Wt), axis=1)))
        inv_err = float(np.mean([np.linalg.norm(inverse_chart(sur, solve(w), np.full(M, 1/M)) - w)
                                 for w in Wt[:30]]))
        rows.append(dict(p=int(p), n=int(len(Wp)), h_d=h_d, f_err=sup_err, psi_err=inv_err))
        print(f"  p={p:2d} n={len(Wp):3d}  h_d={h_d:.4f}  ||fhat-fpf||={sup_err:.4e}  ||psihat-psi||={inv_err:.4e}")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "quadratic_validation.json"), "w") as f:
        json.dump({"rows": rows, "anchors": qt.A.tolist()}, f, indent=2)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=envs.ALL_KEYS)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-quadratic", action="store_true")
    args = ap.parse_args()

    if not args.skip_quadratic:
        run_quadratic_validation(seed=args.seed)
    for key in args.envs:
        run_env(key, CONFIG[key], quick=args.quick, seed=args.seed)
    print("\nDone. Results in", RESULTS)


if __name__ == "__main__":
    main()
