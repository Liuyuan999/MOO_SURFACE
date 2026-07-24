"""Verify the pre-existing backbone (mdp, envs, soft_solver): env builds + bandit closed form.

Run:  python -m experiment.tests.test_backbone   (from Multi_objective_SURF/)
"""
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, ".")

from experiment.surface import envs, soft_solver
from experiment.surface.mdp import MDP


def test_env_builds():
    print("== env builds ==")
    for key in envs.ALL_KEYS:
        spec = envs.get_spec(key)
        t0 = time.time()
        m = spec.build()
        dt = time.time() - t0
        # per-objective monotonicity sanity: heavier weight on obj j should not decrease f_j
        M = m.M
        center = np.ones(M) / M
        f_center = soft_solver.f_pf(m, center, beta=0.1)
        bumps = []
        for j in range(M):
            w = center.copy()
            w[j] += 0.5
            w /= w.sum()
            fj = soft_solver.f_pf(m, w, beta=0.1)
            bumps.append(fj[j] - f_center[j])
        mono = all(b >= -1e-6 for b in bumps)
        assert np.all(np.isfinite(f_center)), f"{key}: non-finite f_PF"
        print(f"  {spec.display:22s} n={m.n:6d} A={m.A} M={m.M} gamma={m.gamma} "
              f"build={dt:5.2f}s  f(center)={np.array2string(f_center, precision=3)}  "
              f"monotone_bump={'ok' if mono else 'FAIL '+str(bumps)}")
        assert mono, f"{key}: increasing w_j decreased f_j: {bumps}"
    print("  env builds OK\n")


def test_bandit_closed_form():
    """Single-state (bandit) MDP: soft policy = softmax(w.R_a / beta), f_PF = sum_a pi_a R_a.

    This matches surf_arxiv_knot's entropic-bandit closed form x_w* = SoftMax(R_0 + beta^{-1} w.R)
    with uniform pi_ref (R_0 = log(1/A) cancels in the softmax).
    """
    print("== bandit closed form ==")
    rng = np.random.default_rng(0)
    A, M = 5, 3
    Ra = rng.uniform(-1.0, 1.0, size=(A, M))     # reward vector per arm
    gamma = 0.9
    n = 2                                         # state 0 (decision) + sink (index 1)
    R = np.zeros((n, A, M))
    R[0, :, :] = Ra                               # reward realized on the one-shot action
    Ps = []
    for a in range(A):
        rows = [0, 1]; cols = [1, 1]; data = [1.0, 1.0]   # 0->sink, sink->sink
        Ps.append(sp.csr_matrix((data, (rows, cols)), shape=(n, n)))
    m = MDP(name="bandit", P=Ps, R=R, start=0, sink=1, gamma=gamma, M=M, A=A, n=n, states=[0, 1])

    max_err = 0.0
    for beta in [0.05, 0.1, 0.5, 1.0]:
        for _ in range(20):
            w = rng.dirichlet(np.ones(M))
            V, Q, pi = soft_solver.soft_value_iteration(m, w, beta=beta)
            pi_cf = np.exp((Ra @ w) / beta)
            pi_cf /= pi_cf.sum()
            f_solver = soft_solver.f_pf(m, w, beta=beta)
            f_cf = pi_cf @ Ra
            max_err = max(max_err, np.max(np.abs(pi[0] - pi_cf)), np.max(np.abs(f_solver - f_cf)))
    print(f"  max |pi - softmax| and |f - closed form| over 80 cases: {max_err:.2e}")
    assert max_err < 1e-8, f"bandit closed-form mismatch: {max_err}"
    print("  bandit closed form OK\n")


if __name__ == "__main__":
    test_bandit_closed_form()
    test_env_builds()
    print("ALL BACKBONE TESTS PASSED")
