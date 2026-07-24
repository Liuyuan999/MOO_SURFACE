"""Finite-K entropy/KL-regularized softmax policy-gradient training, in policy space (tabular).

This is the *learning* inner solver (contrast with the exact planning in soft_solver.py): it does NOT
assume any closed form for the optimal policy. It parameterizes a tabular softmax policy
pi_theta(a|s)=softmax(theta[s,.]) and runs K exact-gradient ascent steps on the KL-regularized return

    J(theta; w) = E[ sum_t gamma^t ( w.r(s_t,a_t) - beta * KL(pi(.|s_t) || pi_ref(.|s_t)) ) ],

warm-started from theta0. Exact (non-sampled) gradients are used for reproducibility on these tabular
testbeds; the only inexactness is the finite step count K (the realistic "imprecise inner solver"
regime of the paper). With K -> infinity the returns match soft value iteration -- see `validate`,
which is the empirical check of the soft/Gibbs-optimality claim.

Entropy-regularized softmax policy gradient (exact):
    Q(s,a) = w.r(s,a) - beta*log(pi(a|s)/pi_ref(a|s)) + gamma * (P_a V)(s)   (soft, immediate KL folded in)
    V(s)   = sum_a pi(a|s) Q(s,a)
    dJ/dtheta[s,a] = d(s) * pi(a|s) * (Q(s,a) - V(s))                        (d = discounted occupancy)
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .mdp import MDP
from .soft_solver import policy_eval_vector


# global inner-step counter (for verifying budget parity between methods)
_STEPS = [0]


def reset_step_count():
    _STEPS[0] = 0


def step_count() -> int:
    return _STEPS[0]


def _softmax_rows(Theta: np.ndarray) -> np.ndarray:
    Z = Theta - Theta.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def _PV(mdp: MDP, V: np.ndarray) -> np.ndarray:
    return np.column_stack([mdp.P[a] @ V for a in range(mdp.A)])       # (n, A)


def _soft_value(mdp, g, pi, logratio, beta, V, tol=1e-9, max_sweeps=5000):
    """Policy evaluation of the regularized return under pi (warm-started V)."""
    for _ in range(max_sweeps):
        Q = g - beta * logratio + mdp.gamma * _PV(mdp, V)
        Vn = np.sum(pi * Q, axis=1)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    Q = g - beta * logratio + mdp.gamma * _PV(mdp, V)
    return V, Q


def _occupancy(mdp, pi, d, rho0, tol=1e-9, max_sweeps=5000):
    """Discounted state occupancy d(s) = (1-gamma) sum_t gamma^t P(s_t=s) under pi (warm-started)."""
    for _ in range(max_sweeps):
        dP = np.zeros(mdp.n)
        for a in range(mdp.A):
            dP += mdp.P[a].T @ (d * pi[:, a])
        dn = (1.0 - mdp.gamma) * rho0 + mdp.gamma * dP
        if np.max(np.abs(dn - d)) < tol:
            d = dn
            break
        d = dn
    return d


def pg_train(mdp: MDP, w: np.ndarray, beta: float, K: int, lr: float,
             theta0: Optional[np.ndarray] = None, V0: Optional[np.ndarray] = None
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run K exact entropy-regularized softmax PG steps (warm-started). Returns (theta, V, f) where
    f = per-objective returns of the resulting (finite-K, generally not converged) policy."""
    n, A = mdp.n, mdp.A
    logA = np.log(A)                                   # pi_ref = uniform
    g = mdp.scalar_reward(w)                           # (n, A)
    theta = np.zeros((n, A)) if theta0 is None else theta0.copy()
    V = np.zeros(n) if V0 is None else V0.copy()
    rho0 = np.zeros(n); rho0[mdp.start] = 1.0
    d = rho0.copy()
    _STEPS[0] += int(K)
    for _ in range(int(K)):
        pi = _softmax_rows(theta)
        logratio = np.log(np.clip(pi, 1e-12, None)) + logA
        V, Q = _soft_value(mdp, g, pi, logratio, beta, V)
        d = _occupancy(mdp, pi, d, rho0)
        adv = Q - V[:, None]
        theta = theta + lr * (d[:, None] * pi * adv)
        theta -= theta.mean(axis=1, keepdims=True)     # softmax gauge fix (keeps theta bounded)
    pi = _softmax_rows(theta)
    f = policy_eval_vector(mdp, pi)[mdp.start].copy()
    return theta, V, f


def npg_train(mdp: MDP, w: np.ndarray, beta: float, K: int, lr: float,
              theta0: Optional[np.ndarray] = None, V0: Optional[np.ndarray] = None
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Entropy-regularized *natural* policy gradient (a standard PG variant). The Fisher
    preconditioning removes the occupancy weighting d(s), so it does not stall at low-visitation
    states the way vanilla softmax PG does on navigation MDPs. Update drives the logits toward the
    soft Q-values: theta <- (1-lr) theta + lr * Q_task/beta, with Q_task=r_w+gamma*(P V) and V the
    soft value of the current policy. Warm-started; converges linearly to the soft/Gibbs optimum."""
    n, A = mdp.n, mdp.A
    logA = np.log(A)
    g = mdp.scalar_reward(w)
    theta = np.zeros((n, A)) if theta0 is None else theta0.copy()
    V = np.zeros(n) if V0 is None else V0.copy()
    _STEPS[0] += int(K)
    for _ in range(int(K)):
        pi = _softmax_rows(theta)
        logratio = np.log(np.clip(pi, 1e-12, None)) + logA
        V, _ = _soft_value(mdp, g, pi, logratio, beta, V)
        Q_task = g + mdp.gamma * _PV(mdp, V)                 # soft task Q under current policy
        theta = (1.0 - lr) * theta + lr * (Q_task / beta)
        theta -= theta.mean(axis=1, keepdims=True)
    pi = _softmax_rows(theta)
    f = policy_eval_vector(mdp, pi)[mdp.start].copy()
    return theta, V, f


def validate(mdp: MDP, beta: float, K: int = 4000, lr: float = 1.0, n_weights: int = 5, seed: int = 0):
    """Empirical check: finite/large-K PG returns should match the exact soft-VI (Gibbs) returns."""
    from . import soft_solver as ss
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_weights):
        w = rng.dirichlet(np.ones(mdp.M))
        f_pg = pg_train(mdp, w, beta, K, lr)[2]
        f_vi = ss.f_pf(mdp, w, beta)
        gaps.append(float(np.linalg.norm(f_pg - f_vi)))
    return dict(max_gap=max(gaps), mean_gap=float(np.mean(gaps)))
