"""KL-regularized soft-value iteration for finite discounted MDP adapters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve as linear_solve

from surface.runtime.work import WorkCounters

Array = np.ndarray


def _logsumexp(values: Array, axis: int) -> Array:
    maximum = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(maximum, axis=axis) + np.log(np.exp(values - maximum).sum(axis=axis))


@dataclass(frozen=True)
class SoftValueIterationResult:
    values: Array
    q_values: Array
    policy: Array
    iterations: int
    bellman_residual: float
    work: WorkCounters


@dataclass(frozen=True)
class KLSoftValueIteration:
    """Optimize scalarized rewards with a KL penalty to a behavior policy.

    Rewards follow the maximization convention.  An objective adapter is
    responsible for recording any minimization-orientation conversion before
    invoking this finite-MDP solver.
    """

    transitions: Array
    rewards: Array
    behavior_policy: Array
    discount: float
    temperature: float
    tolerance: float = 1e-9
    max_iterations: int = 100_000

    def __post_init__(self) -> None:
        transitions = np.asarray(self.transitions, dtype=float)
        rewards = np.asarray(self.rewards, dtype=float)
        behavior = np.asarray(self.behavior_policy, dtype=float)
        if transitions.ndim != 3 or transitions.shape[0] != transitions.shape[2]:
            raise ValueError("transitions must have shape (states, actions, states)")
        states, actions, _ = transitions.shape
        if rewards.shape[:2] != (states, actions) or rewards.ndim != 3:
            raise ValueError("rewards must have shape (states, actions, objectives)")
        if behavior.shape != (states, actions) or np.any(behavior <= 0.0):
            raise ValueError("behavior policy must be strictly positive with shape (states, actions)")
        if not np.allclose(transitions.sum(axis=2), 1.0, atol=1e-10):
            raise ValueError("transition rows must sum to one")
        if not np.allclose(behavior.sum(axis=1), 1.0, atol=1e-10):
            raise ValueError("behavior-policy rows must sum to one")
        if not 0.0 <= self.discount < 1.0 or self.temperature <= 0.0 or self.tolerance <= 0.0:
            raise ValueError("invalid discount, temperature, or tolerance")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        object.__setattr__(self, "transitions", transitions)
        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "behavior_policy", behavior)

    def solve(
        self, objective_weights: Array, initial_values: Array | None = None,
    ) -> SoftValueIterationResult:
        weights = np.asarray(objective_weights, dtype=float)
        if weights.shape != (self.rewards.shape[2],) or np.any(weights < 0.0) or weights.sum() <= 0.0:
            raise ValueError("objective_weights must be a nonnegative nonzero objective vector")
        scalar_rewards = np.einsum("sao,o->sa", self.rewards, weights)
        values = (
            np.zeros(self.transitions.shape[0], dtype=float)
            if initial_values is None else np.asarray(initial_values, dtype=float).copy()
        )
        if values.shape != (self.transitions.shape[0],) or not np.all(np.isfinite(values)):
            raise ValueError("initial_values must be one finite value per state")
        log_behavior = np.log(self.behavior_policy)
        identity = np.eye(self.transitions.shape[0])
        for iteration in range(1, self.max_iterations + 1):
            q_values = scalar_rewards + self.discount * np.einsum("sat,t->sa", self.transitions, values)
            updated = self.temperature * _logsumexp(log_behavior + q_values / self.temperature, axis=1)
            residual = float(np.max(np.abs(updated - values)))
            if residual <= self.tolerance:
                values = updated
                break
            # Newton's method for the smooth soft-Bellman fixed point. Its
            # Jacobian is I - gamma P_pi. A residual-decreasing line search
            # retains a value-iteration fallback but avoids the slow
            # O(1/(1-gamma)) contraction at gamma=0.999.
            logits = log_behavior + q_values / self.temperature
            policy = np.exp(logits - _logsumexp(logits, axis=1)[:, None])
            policy_transition = np.einsum("sa,sat->st", policy, self.transitions)
            step = linear_solve(
                identity - self.discount * policy_transition,
                updated - values,
                assume_a="gen",
                check_finite=False,
            )
            accepted = False
            damping = 1.0
            for _ in range(12):
                candidate = values + damping * step
                candidate_q = scalar_rewards + self.discount * np.einsum(
                    "sat,t->sa", self.transitions, candidate,
                )
                candidate_updated = self.temperature * _logsumexp(
                    log_behavior + candidate_q / self.temperature, axis=1,
                )
                if np.max(np.abs(candidate_updated - candidate)) < residual:
                    values = candidate
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                values = updated
        else:
            iteration = self.max_iterations
        q_values = scalar_rewards + self.discount * np.einsum("sat,t->sa", self.transitions, values)
        logits = log_behavior + q_values / self.temperature
        normalizer = _logsumexp(logits, axis=1)[:, None]
        policy = np.exp(logits - normalizer)
        states, actions, _ = self.transitions.shape
        return SoftValueIterationResult(
            values=values,
            q_values=q_values,
            policy=policy,
            iterations=iteration,
            bellman_residual=residual,
            work=WorkCounters(auxiliary_evaluations=iteration * states * actions),
        )
