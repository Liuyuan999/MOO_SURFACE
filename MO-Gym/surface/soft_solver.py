"""KL/entropy-regularized soft value iteration + exact vector policy evaluation.

This is the SURFACE *probe*: for a weight w in the simplex it returns the KL-regularized
solution point f_PF(w) = (V_1^{pi_w}, ..., V_M^{pi_w}), the per-objective expected discounted
returns of the soft-optimal (Gibbs) policy. With reference policy pi_ref (default uniform) and
temperature beta>0, pi_w varies smoothly and injectively with w, so {f_PF(w)} is the smooth
(M-1)-manifold that SURFACE's assumptions require (the hidden-strong-convexity realization of
surf_arxiv_knot.tex, generalized to M>=3).

Soft Bellman backup (uniform pi_ref, contraction modulus gamma):
    Q(s,a) = r_w(s,a) + gamma * sum_s' P(s'|s,a) V(s')
    V(s)   = beta * logsumexp_a( Q(s,a)/beta ) - beta*log(A)
    pi_w(a|s) = softmax_a( Q(s,a)/beta )
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.special import logsumexp

from .mdp import MDP


def _q_from_v(mdp: MDP, r_w: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Q(s,a) = r_w(s,a) + gamma * (P_a V)(s), shape (n, A)."""
    Q = np.empty((mdp.n, mdp.A), dtype=np.float64)
    for a in range(mdp.A):
        Q[:, a] = r_w[:, a] + mdp.gamma * (mdp.P[a] @ V)
    return Q


def soft_value_iteration(
    mdp: MDP,
    w: np.ndarray,
    beta: float,
    tol: float = 1e-11,
    max_iter: int = 100000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (V, Q, pi) for the KL-regularized scalarized problem with weight w."""
    if beta <= 0:
        raise ValueError("beta must be > 0 (beta->0 is the degenerate deterministic limit)")
    r_w = mdp.scalar_reward(w)                     # (n, A)
    logA = np.log(mdp.A)
    V = np.zeros(mdp.n, dtype=np.float64)
    for _ in range(max_iter):
        Q = _q_from_v(mdp, r_w, V)
        Vnew = beta * logsumexp(Q / beta, axis=1) - beta * logA
        if np.max(np.abs(Vnew - V)) < tol:
            V = Vnew
            break
        V = Vnew
    Q = _q_from_v(mdp, r_w, V)
    logits = Q / beta
    logits -= logits.max(axis=1, keepdims=True)
    pi = np.exp(logits)
    pi /= pi.sum(axis=1, keepdims=True)
    return V, Q, pi


def policy_eval_vector(
    mdp: MDP,
    pi: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 100000,
) -> np.ndarray:
    """Exact vector policy evaluation: V_m = r_pi + gamma P_pi V_m, returns (n, M)."""
    r_pi = np.zeros((mdp.n, mdp.M), dtype=np.float64)
    for a in range(mdp.A):
        r_pi += pi[:, a:a + 1] * mdp.R[:, a, :]
    Vm = np.zeros((mdp.n, mdp.M), dtype=np.float64)
    for _ in range(max_iter):
        PV = np.zeros_like(Vm)
        for a in range(mdp.A):
            PV += pi[:, a:a + 1] * (mdp.P[a] @ Vm)
        Vnew = r_pi + mdp.gamma * PV
        if np.max(np.abs(Vnew - Vm)) < tol:
            Vm = Vnew
            break
        Vm = Vnew
    return Vm


def f_pf(mdp: MDP, w: np.ndarray, beta: float, return_policy: bool = False):
    """The probe: KL-regularized per-objective returns f_PF(w) at the start state, shape (M,)."""
    _, _, pi = soft_value_iteration(mdp, w, beta)
    Vm = policy_eval_vector(mdp, pi)
    fw = Vm[mdp.start].copy()
    return (fw, pi) if return_policy else fw


def sweep(mdp: MDP, W: np.ndarray, beta: float, progress: Optional[str] = None) -> np.ndarray:
    """Evaluate f_PF at a batch of weights W (K, M) -> (K, M)."""
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    out = np.empty((W.shape[0], mdp.M), dtype=np.float64)
    for k, w in enumerate(W):
        out[k] = f_pf(mdp, w, beta)
        if progress and (k % max(1, W.shape[0] // 10) == 0):
            print(f"  [{progress}] {k+1}/{W.shape[0]}", flush=True)
    return out
