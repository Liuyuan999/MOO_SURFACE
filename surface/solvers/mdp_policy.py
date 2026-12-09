"""Shared scalarized solver and independent evaluators for finite MOMDPs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve as linear_solve
import torch

from surface.api.solver import SolverRequest, SolverResult
from surface.benchmarks.mogym.tabular import TabularMOMDP
from surface.runtime.work import WorkCounters
from surface.solvers.mdp import KLSoftValueIteration

Array = np.ndarray


@dataclass(frozen=True)
class PolicyEvaluation:
    vector_values: Array
    initial_return: Array
    linear_system_residual: float


def evaluate_policy(model: TabularMOMDP, policy: Array) -> PolicyEvaluation:
    """Independently evaluate a stationary policy by a direct linear solve."""
    probabilities = np.asarray(policy, dtype=float)
    if probabilities.shape != model.transitions.shape[:2]:
        raise ValueError("policy shape does not match the finite MDP")
    if np.any(probabilities < 0.0) or not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-10,
    ):
        raise ValueError("policy rows must be nonnegative and sum to one")
    transition = np.einsum("sa,sat->st", probabilities, model.transitions)
    reward = np.einsum("sa,sao->so", probabilities, model.rewards)
    system = np.eye(len(transition)) - model.discount * transition
    values = linear_solve(system, reward, assume_a="gen", check_finite=False)
    residual = float(np.max(np.abs(system @ values - reward)))
    return PolicyEvaluation(values, values[model.initial_state], residual)


def evaluate_regularized_policy(
    model: TabularMOMDP,
    policy: Array,
    weights: Array,
    *,
    temperature: float,
) -> Array:
    """Directly evaluate scalar reward minus per-state KL regularization."""
    probabilities = np.asarray(policy, dtype=float)
    preferences = np.asarray(weights, dtype=float)
    behavior = model.behavior_policy
    transition = np.einsum("sa,sat->st", probabilities, model.transitions)
    scalar_reward = np.einsum("sa,sao,o->s", probabilities, model.rewards, preferences)
    log_ratio = np.log(np.maximum(probabilities, 1e-300) / behavior)
    regularized_reward = scalar_reward - temperature * np.sum(
        probabilities * log_ratio, axis=1,
    )
    return linear_solve(
        np.eye(len(transition)) - model.discount * transition,
        regularized_reward,
        assume_a="gen",
        check_finite=False,
    )


@dataclass(frozen=True)
class KLMOPolicySolver:
    """Batched minimization-contract wrapper around exact soft value iteration."""

    model: TabularMOMDP
    temperature: float
    tolerance: float = 1e-11
    max_iterations: int = 100_000

    def __post_init__(self) -> None:
        if self.temperature <= 0.0 or self.tolerance <= 0.0 or self.max_iterations < 1:
            raise ValueError("invalid soft-value solver settings")

    def solve(self, request: SolverRequest) -> SolverResult:
        if request.weights.shape[1] != self.model.objectives:
            raise ValueError("weight dimension does not match the finite MDP")
        policies, objectives, slots = [], [], []
        auxiliary_work = 0
        warm_starts = (
            [None] * len(request.weights)
            if request.warm_starts is None else list(request.warm_starts)
        )
        if len(warm_starts) != len(request.weights):
            raise ValueError("warm-start count must match weight count")
        for raw_weights, warm_start in zip(request.weights, warm_starts):
            weights = raw_weights / raw_weights.sum()
            solver = KLSoftValueIteration(
                transitions=self.model.transitions,
                rewards=self.model.rewards,
                behavior_policy=self.model.behavior_policy,
                discount=self.model.discount,
                temperature=self.temperature,
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
            initial_values = None
            if warm_start is not None:
                warm_policy = np.asarray(warm_start, dtype=float).reshape(
                    self.model.transitions.shape[:2]
                )
                initial_values = evaluate_regularized_policy(
                    self.model, warm_policy, weights, temperature=self.temperature,
                )
            result = solver.solve(weights, initial_values=initial_values)
            evaluation = evaluate_policy(self.model, result.policy)
            regularized = evaluate_regularized_policy(
                self.model, result.policy, weights, temperature=self.temperature,
            )
            discrepancy = float(np.max(np.abs(regularized - result.values)))
            policies.append(result.policy.reshape(-1))
            objectives.append(-evaluation.initial_return)
            auxiliary_work += result.work.auxiliary_evaluations
            slots.append({
                "solution_success": bool(result.bellman_residual <= self.tolerance),
                "iterations": int(result.iterations),
                "bellman_residual": float(result.bellman_residual),
                "regularized_value_discrepancy": discrepancy,
                "policy_evaluation_linear_residual": evaluation.linear_system_residual,
                "scalarized_vector_return": float(weights @ evaluation.initial_return),
                "initial_vector_return": evaluation.initial_return.tolist(),
                "warm_start_used": warm_start is not None,
            })
        count = len(request.weights)
        return SolverResult(
            decisions=np.asarray(policies),
            objectives=np.asarray(objectives),
            work=WorkCounters(
                scalarized_solves=count,
                terminal_solves=count if request.terminal else 0,
                auxiliary_evaluations=auxiliary_work,
            ),
            diagnostics={
                "solver": "kl_soft_value_iteration",
                "objective_orientation": "minimize_negative_expected_discounted_return",
                "temperature": self.temperature,
                "tolerance": self.tolerance,
                "warm_starts_supported": True,
                "slots": slots,
            },
        )


@dataclass
class TorchPolicyGradientMOSolver:
    """DST-style Adam updates of policy logits through exact occupancy solves."""

    model: TabularMOMDP
    temperature: float
    learning_rate: float = 0.02
    endpoint_learning_rate: float = 0.01
    inner_steps: int = 100
    endpoint_steps: int = 500
    tolerance: float = 1e-8
    device: str = "cuda"

    def __post_init__(self) -> None:
        if (
            self.temperature <= 0.0
            or self.learning_rate <= 0.0
            or self.endpoint_learning_rate <= 0.0
        ):
            raise ValueError("temperature and learning rate must be positive")
        if self.inner_steps < 1 or self.endpoint_steps < 1 or self.tolerance <= 0.0:
            raise ValueError("invalid policy-gradient iteration settings")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA policy update requested but CUDA is unavailable")
        self._device = torch.device(self.device)
        self._transitions = torch.as_tensor(
            self.model.transitions, dtype=torch.float32, device=self._device,
        )
        self._rewards = torch.as_tensor(
            self.model.rewards, dtype=torch.float32, device=self._device,
        )
        self._initial = torch.zeros(
            len(self.model.transitions), dtype=torch.float32, device=self._device,
        )
        self._initial[self.model.initial_state] = 1.0
        self._behavior = torch.as_tensor(
            self.model.behavior_policy, dtype=torch.float32, device=self._device,
        )
        self._anchor_logits: dict[int, Array] = {}

    @staticmethod
    def _policy_to_logits(policy: Array) -> Array:
        probabilities = np.asarray(policy, dtype=float)
        logits = np.log(np.clip(probabilities, 1e-32, 1.0))
        return logits - logits.mean(axis=1, keepdims=True)

    def _initial_logits(self, weights: Array, warm_start: Array | None) -> Array:
        states, actions = self.model.transitions.shape[:2]
        if warm_start is not None:
            policy = np.asarray(warm_start, dtype=float).reshape(states, actions)
            return self._policy_to_logits(policy)
        if len(self._anchor_logits) == self.model.objectives:
            return sum(
                float(weights[index]) * self._anchor_logits[index]
                for index in range(self.model.objectives)
            )
        return np.zeros((states, actions), dtype=np.float32)

    def _evaluate_torch(self, logits: torch.Tensor, weights: torch.Tensor):
        policy = torch.softmax(logits, dim=1)
        transition = torch.einsum("sa,sat->st", policy, self._transitions)
        system = torch.eye(
            len(transition), dtype=transition.dtype, device=transition.device,
        ) - self.model.discount * transition
        occupancy = torch.linalg.solve(
            system.T, (1.0 - self.model.discount) * self._initial,
        )
        state_action = occupancy[:, None] * policy
        returns = torch.einsum("sa,sao->o", state_action, self._rewards)
        log_ratio = torch.log(policy + 1e-12) - torch.log(self._behavior + 1e-12)
        regularization = self.temperature * torch.sum(state_action * log_ratio)
        scalar = torch.dot(weights, returns) - regularization
        return scalar, policy, returns, regularization

    def _solve_one(
        self,
        weights: Array,
        warm_start: Array | None,
        steps: int,
        learning_rate: float,
    ) -> tuple[Array, Array, dict]:
        normalized_weights = np.asarray(weights, dtype=float)
        normalized_weights /= normalized_weights.sum()
        logits = torch.tensor(
            self._initial_logits(normalized_weights, warm_start),
            dtype=torch.float32,
            device=self._device,
            requires_grad=True,
        )
        weight_tensor = torch.as_tensor(
            normalized_weights, dtype=torch.float32, device=self._device,
        )
        optimizer = torch.optim.Adam((logits,), lr=learning_rate)
        previous = None
        objective_change = float("inf")
        gradient_norm = float("inf")
        executed = 0
        for executed in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            scalar, _, _, _ = self._evaluate_torch(logits, weight_tensor)
            (-scalar).backward()
            gradient_norm = float(torch.linalg.vector_norm(logits.grad).detach().cpu())
            optimizer.step()
            value = float(scalar.detach().cpu())
            objective_change = float("inf") if previous is None else abs(value - previous)
            previous = value
            if objective_change < self.tolerance:
                break
        with torch.no_grad():
            scalar, policy, normalized_returns, regularization = self._evaluate_torch(
                logits, weight_tensor,
            )
        policy_np = policy.detach().cpu().numpy().astype(float)
        evaluation = evaluate_policy(self.model, policy_np)
        return_scale = 1.0 - self.model.discount
        independent_returns = return_scale * evaluation.initial_return
        regularized = evaluate_regularized_policy(
            self.model, policy_np, normalized_weights, temperature=self.temperature,
        )
        independent_scalar = return_scale * regularized[self.model.initial_state]
        torch_returns = normalized_returns.detach().cpu().numpy().astype(float)
        scalar_value = float(scalar.detach().cpu())
        diagnostic = {
            "solution_success": bool(
                np.all(np.isfinite(policy_np))
                and np.all(np.isfinite(independent_returns))
                and np.isfinite(scalar_value)
            ),
            "iterations": int(executed),
            "configured_steps": int(steps),
            "learning_rate": float(learning_rate),
            "objective_change": objective_change,
            "gradient_norm": gradient_norm,
            "regularized_value_discrepancy": abs(scalar_value - independent_scalar),
            "policy_evaluation_linear_residual": return_scale * evaluation.linear_system_residual,
            "policy_return_discrepancy": float(np.max(np.abs(torch_returns - independent_returns))),
            "scalarized_vector_return": float(normalized_weights @ independent_returns),
            "initial_vector_return": independent_returns.tolist(),
            "regularization": float(regularization.detach().cpu()),
            "return_scale": return_scale,
            "warm_start_used": warm_start is not None or bool(self._anchor_logits),
        }
        return policy_np.reshape(-1), -independent_returns, diagnostic

    def solve(self, request: SolverRequest) -> SolverResult:
        if request.weights.shape[1] != self.model.objectives:
            raise ValueError("weight dimension does not match the finite MDP")
        warm_starts = (
            [None] * len(request.weights)
            if request.warm_starts is None else list(request.warm_starts)
        )
        corner_indices = [
            index for index, weights in enumerate(request.weights)
            if float(np.max(weights / weights.sum())) >= 1.0 - 1e-8
        ]
        remaining = [index for index in range(len(request.weights)) if index not in corner_indices]
        order = corner_indices + remaining
        policies: list[Array | None] = [None] * len(request.weights)
        objectives: list[Array | None] = [None] * len(request.weights)
        slots: list[dict | None] = [None] * len(request.weights)
        total_steps = 0
        for index in order:
            weights = request.weights[index] / request.weights[index].sum()
            is_corner = float(np.max(weights)) >= 1.0 - 1e-8
            configured_steps = (
                request.inner_steps
                if request.inner_steps is not None
                else (self.endpoint_steps if is_corner else self.inner_steps)
            )
            policy, objective, slot = self._solve_one(
                weights,
                warm_starts[index],
                configured_steps,
                self.endpoint_learning_rate if is_corner else self.learning_rate,
            )
            policies[index], objectives[index], slots[index] = policy, objective, slot
            total_steps += int(slot["iterations"])
            if is_corner:
                corner = int(np.argmax(weights))
                self._anchor_logits[corner] = self._policy_to_logits(
                    policy.reshape(self.model.transitions.shape[:2]),
                )
        count = len(request.weights)
        return SolverResult(
            decisions=np.asarray(policies, dtype=float),
            objectives=np.asarray(objectives, dtype=float),
            work=WorkCounters(
                scalarized_solves=count,
                terminal_solves=count if request.terminal else 0,
                gradient_steps=total_steps,
                auxiliary_evaluations=total_steps,
            ),
            diagnostics={
                "solver": "linked_dst_policy_logit_adam",
                "objective_orientation": "minimize_negative_normalized_discounted_return",
                "temperature": self.temperature,
                "learning_rate": self.learning_rate,
                "endpoint_learning_rate": self.endpoint_learning_rate,
                "inner_steps": self.inner_steps,
                "endpoint_steps": self.endpoint_steps,
                "tolerance": self.tolerance,
                "device": str(self._device),
                "warm_starts_supported": True,
                "slots": slots,
            },
        )
