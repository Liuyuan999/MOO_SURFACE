"""Budget-matched finite-K policy-gradient experiment (policy space).

Each scalarization is solved by finite-K natural policy-gradient training (surface/policy_grad.py),
not exact planning. Budget protocol (as requested): both methods use the SAME N and the SAME total
inner-optimization budget per slot,  (inner_rounds K) x (outer_rounds T)  =  uniform's rounds.

  SURFACE : N weight slots; T outer rounds; each round runs K warm-started NPG steps per slot, then
            refines the FREE weights by a CVT of the current surrogate front (vertices pinned).
            Total NPG steps per slot = T*K.
  uniform : N fixed evenly-spaced weights; T*K warm-started NPG steps per slot. Total = T*K.

Both output N final solutions from an identical N * T * K inner-step budget. The reference front is
the exact KL-regularized front (soft VI), which NPG matches as K grows.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from surface import baselines, cvt, envs, metrics
from surface import soft_solver as ss
from surface.policy_grad import npg_train, reset_step_count, step_count
from surface.quadratic import simplex_tangent_basis
from surface.surrogate import Surrogate, estimate_J_batch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

CONFIG = {
    "deep-sea-treasure": dict(N=15, beta=2.0, T=8, K=6, lr=0.5, cloud_n=4000, ref_n=201),
    "resource-gathering": dict(N=28, beta=0.05, T=8, K=6, lr=0.5, cloud_n=4000, ref_n=496),
    "fruit-tree":        dict(N=48, beta=4.0, T=8, K=6, lr=0.5, cloud_n=5000, ref_n=800),
    "four-room":         dict(N=28, beta=0.2, T=6, K=5, lr=0.5, cloud_n=4000, ref_n=210),
}


def _rs(n, M, seed):
    return np.random.default_rng(seed).dirichlet(np.ones(M), size=n)


def _j_weights(sur, cloud_W, M):
    return np.clip(estimate_J_batch(sur, cloud_W, simplex_tangent_basis(M)), 1e-12, None)


def train_slots(mdp, W, beta, K, lr, thetas, Vs):
    """One outer round: K warm-started NPG steps for every slot. Returns F and updated warm starts."""
    F = np.zeros((len(W), mdp.M))
    for i, w in enumerate(W):
        thetas[i], Vs[i], F[i] = npg_train(mdp, w, beta, K, lr, theta0=thetas[i], V0=Vs[i])
    return F


def run_surface_pg(mdp, M, beta, N, T, K, lr, cfg, seed=0):
    vertsW = np.eye(M)
    W, vidx = cvt.init_generators(vertsW, n_free=N - M, seed=seed)
    thetas, Vs = [None] * N, [None] * N
    cloudW = np.vstack([vertsW, _rs(cfg["cloud_n"], M, seed + 1)])
    for t in range(T):
        F = train_slots(mdp, W, beta, K, lr, thetas, Vs)      # warm-started K steps/slot
        if t < T - 1:                                          # refine free weights on current front
            sur = Surrogate(W, F, kind="rbf")
            cw = _j_weights(sur, cloudW, M)
            W, _, _ = cvt.lloyd_cvt(sur, W, vidx, cloudW, cloud_weights=cw, n_iter=40)
    return W, F


def uniform_design(N, M, seed=0):
    """Exactly N evenly-spaced weights: the M vertices + (N-M) sub-sampled Das-Dennis interior points."""
    dd = baselines.das_dennis_for_budget(M, N - M)[0]        # >= N-M points
    idx = np.linspace(0, len(dd) - 1, N - M).astype(int)
    return np.vstack([np.eye(M), dd[idx]])


def run_uniform_pg(mdp, M, beta, N, T, K, lr, seed=0):
    W = uniform_design(N, M, seed)                           # exactly N points (fair vs SURFACE's N)
    thetas, Vs = [None] * len(W), [None] * len(W)
    F = None
    for _ in range(T):                                         # T*K warm-started steps at fixed weights
        F = train_slots(mdp, W, beta, K, lr, thetas, Vs)
    return W, F


def evaluate(F, ref, eum_W, ref_point):
    mr = metrics.mesh_ratio(F, ref)
    return dict(cv_nn=metrics.cv_nn(F), cv_vol=metrics.cv_vol(F), mesh=mr[0], fill=mr[1],
                igd=metrics.igd(ref, F), hv=metrics.hypervolume(F, ref_point),
                eum=metrics.eum(F, eum_W))


def run_env(key, quick=False, seed=0, budget_sweep=False):
    spec = envs.get_spec(key)
    M = spec.M
    c = dict(CONFIG[key])
    if quick:
        c["cloud_n"] = min(c["cloud_n"], 800)
        c["ref_n"] = min(c["ref_n"], 120)
    beta = c["beta"]
    mdp = spec.build()
    total = c["T"] * c["K"]
    print(f"\n### {spec.display} (M={M}) PG: N={c['N']}, T={c['T']}, K={c['K']} "
          f"-> {total} NPG steps/slot (both methods), beta={beta}, {mdp.n} states")

    ref = ss.sweep(mdp, np.vstack([np.eye(M), _rs(c["ref_n"], M, seed + 7)]), beta)   # exact KL front
    ref_point = metrics.default_ref_point(ref)
    eum_W = baselines.das_dennis(M, 6 if M <= 3 else 3)

    reset_step_count()
    Ws, Fs = run_surface_pg(mdp, M, beta, c["N"], c["T"], c["K"], c["lr"], c, seed)
    surf_steps = step_count()
    reset_step_count()
    Wu, Fu = run_uniform_pg(mdp, M, beta, c["N"], c["T"], c["K"], c["lr"], seed)
    uni_steps = step_count()
    budget = dict(surface_probes=len(Ws), uniform_probes=len(Wu),
                  surface_inner_steps=surf_steps, uniform_inner_steps=uni_steps,
                  surface_steps_per_probe=surf_steps // len(Ws),
                  uniform_steps_per_probe=uni_steps // len(Wu))
    print(f"  budget parity: SURFACE {len(Ws)} probes x {budget['surface_steps_per_probe']} steps "
          f"= {surf_steps} inner NPG steps | uniform {len(Wu)} probes x "
          f"{budget['uniform_steps_per_probe']} = {uni_steps}")
    out = {"env": key, "display": spec.display, "M": M, "beta": beta, "N": c["N"],
           "T": c["T"], "K": c["K"], "steps_per_slot": total, "budget": budget,
           "surface": evaluate(Fs, ref, eum_W, ref_point),
           "uniform": evaluate(Fu, ref, eum_W, ref_point)}
    print(f"  SURFACE: {out['surface']}")
    print(f"  uniform: {out['uniform']}")

    if budget_sweep:                                           # performance vs total inner budget T*K
        rows = []
        for (Tt, Kk) in [(2, 3), (3, 4), (5, 5), (8, 6), (12, 8)]:
            Ws2, Fs2 = run_surface_pg(mdp, M, beta, c["N"], Tt, Kk, c["lr"], c, seed)
            Wu2, Fu2 = run_uniform_pg(mdp, M, beta, c["N"], Tt, Kk, c["lr"], seed)
            rows.append(dict(steps=Tt * Kk,
                             surf_cvnn=metrics.cv_nn(Fs2), uni_cvnn=metrics.cv_nn(Fu2),
                             surf_igd=metrics.igd(ref, Fs2), uni_igd=metrics.igd(ref, Fu2)))
            print(f"  [budget {Tt*Kk:3d}] cv_nn S/u={rows[-1]['surf_cvnn']:.3f}/{rows[-1]['uni_cvnn']:.3f}"
                  f"  igd S/u={rows[-1]['surf_igd']:.3f}/{rows[-1]['uni_igd']:.3f}")
        out["budget_sweep"] = rows

    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, f"{key}_pg.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(RESULTS, f"{key}_pg.npz"),
                        ref_F=ref, surface_F=Fs, surface_W=Ws, uniform_F=Fu, uniform_W=Wu)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=list(CONFIG))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--budget-sweep", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for key in args.envs:
        run_env(key, quick=args.quick, seed=args.seed, budget_sweep=args.budget_sweep)
    print("\nDone. PG results in", RESULTS)


if __name__ == "__main__":
    main()
