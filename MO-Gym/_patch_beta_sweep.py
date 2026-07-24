"""Regenerate only the beta_sweep field (with the fixed per-beta solve) and patch results JSONs.

The main SURFACE-vs-uniform metrics were produced correctly by run_experiment.py; only the earlier
beta_sweep used the fixed env beta for every entry (bug, now fixed in run_experiment.py). This
recomputes the sweep varying beta and rewrites results/<env>.json['beta_sweep'] in place.
"""
import json
import os

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from surface import baselines, envs
from surface import soft_solver as ss
from surface.quadratic import simplex_tangent_basis
from surface.surrogate import Surrogate, estimate_J
import run_experiment as R


def j_weights(sur, cloud_W, M):
    U = simplex_tangent_basis(M)
    return np.clip(np.array([estimate_J(sur, w, U) for w in cloud_W]), 1e-12, None)


for key in envs.ALL_KEYS:
    path = f"results/{key}.json"
    if not os.path.exists(path):
        print("skip (no results):", key); continue
    spec = envs.get_spec(key); M = spec.M; mdp = spec.build()
    c = R.CONFIG[key]
    sweep = []
    for b in c["betas"]:
        Wpb = np.unique(np.round(np.vstack([np.eye(M), baselines.das_dennis(M, c["probe_p"])]), 9), axis=0)
        surb = Surrogate(Wpb, ss.sweep(mdp, Wpb, b), kind="rbf")     # <-- solve at THIS beta
        cW = np.vstack([np.eye(M), np.random.default_rng(5).dirichlet(np.ones(M), min(c["cloud_n"], 400))])
        Jw = j_weights(surb, cW, M)
        Fb = surb(cW)
        extent = float(np.linalg.norm(Fb.max(0) - Fb.min(0)))
        sweep.append(dict(beta=float(b), J_min=float(Jw.min()), J_max=float(Jw.max()),
                          J_ratio=float(Jw.max() / max(Jw.min(), 1e-12)), front_extent=extent))
    d = json.load(open(path)); d["beta_sweep"] = sweep
    json.dump(d, open(path, "w"), indent=2)
    print(f"{key:20s}", [(r["beta"], round(r["J_ratio"], 1), round(r["front_extent"], 2)) for r in sweep])
print("patched beta_sweep in all result JSONs")
