"""Frozen conditioned-policy adapter for Minecart GPI development comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from surface.api.solver import SolverRequest, SolverResult
from surface.benchmarks.mogym.adapter import make_environment, provenance
from surface.runtime.work import WorkCounters


def _batched_gpi_actions(agent: Any, observations: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Evaluate the pinned GPI rule for a batch without changing the learned model."""
    import torch

    if not agent.weight_support:
        raise RuntimeError("the frozen GPI model has an empty weight support")
    obs = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
    query = torch.as_tensor(weight, dtype=torch.float32, device=agent.device)
    support = torch.stack(agent.weight_support)
    batch, policies = len(obs), len(support)
    flat_obs = obs[:, None, :].expand(batch, policies, obs.shape[-1]).reshape(
        batch * policies, obs.shape[-1]
    )
    flat_support = support[None, :, :].expand(batch, policies, support.shape[-1]).reshape(
        batch * policies, support.shape[-1]
    )
    network = agent.q_nets[0]
    was_training = network.training
    network.eval()
    try:
        with torch.no_grad():
            q_values = network(flat_obs, flat_support).reshape(
                batch, policies, agent.action_dim, agent.reward_dim
            )
            scalar = torch.einsum("r,bkar->bka", query, q_values)
            policy_values, policy_actions = torch.max(scalar, dim=2)
            selected = torch.argmax(policy_values, dim=1)
            actions = policy_actions.gather(1, selected[:, None]).squeeze(1)
    finally:
        network.train(was_training)
    return actions.detach().cpu().numpy().astype(int)


def _batched_soft_gpi_probabilities(
    agent: Any, observations: np.ndarray, weight: np.ndarray, temperature: float,
) -> np.ndarray:
    """KL-to-uniform regularized GPI action probabilities."""
    import torch

    if temperature <= 0.0:
        raise ValueError("soft GPI temperature must be positive")
    if not agent.weight_support:
        raise RuntimeError("the frozen GPI model has an empty weight support")
    obs = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
    query = torch.as_tensor(weight, dtype=torch.float32, device=agent.device)
    support = torch.stack(agent.weight_support)
    batch, policies = len(obs), len(support)
    flat_obs = obs[:, None, :].expand(batch, policies, obs.shape[-1]).reshape(
        batch * policies, obs.shape[-1]
    )
    flat_support = support[None, :, :].expand(batch, policies, support.shape[-1]).reshape(
        batch * policies, support.shape[-1]
    )
    network = agent.q_nets[0]
    was_training = network.training
    network.eval()
    try:
        with torch.no_grad():
            q_values = network(flat_obs, flat_support).reshape(
                batch, policies, agent.action_dim, agent.reward_dim
            )
            scalar = torch.einsum("r,bkar->bka", query, q_values)
            action_values = torch.max(scalar, dim=1).values
            centered = action_values - torch.max(action_values, dim=1, keepdim=True).values
            probabilities = torch.softmax(centered / temperature, dim=1)
    finally:
        network.train(was_training)
    result = probabilities.detach().cpu().double().numpy()
    result /= np.sum(result, axis=1, keepdims=True)
    return result


@dataclass
class FrozenMinecartGPISolver:
    """Expose one immutable conditioned GPI model through the shared solver API."""

    agent: Any
    gamma: float
    evaluation_episodes: int
    evaluation_seed_base: int
    kl_temperature: float = 0.0
    _solve_calls: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must lie in (0,1]")
        if self.evaluation_episodes < 1:
            raise ValueError("evaluation_episodes must be positive")
        if self.kl_temperature < 0.0:
            raise ValueError("kl_temperature must be nonnegative")

    def _evaluate_weight(
        self, weight: np.ndarray, evaluation_episodes: int,
    ) -> tuple[np.ndarray, np.ndarray, int, float]:
        environments, observations = [], []
        for episode in range(evaluation_episodes):
            seed = self.evaluation_seed_base + episode
            environment = make_environment("minecart")
            observation, _ = environment.reset(seed=seed)
            environment.action_space.seed(seed)
            environments.append(environment)
            observations.append(np.asarray(observation, dtype=np.float32))
        returns = np.zeros((evaluation_episodes, 3), dtype=float)
        rngs = [
            np.random.default_rng(self.evaluation_seed_base + episode + 91_000_003)
            for episode in range(evaluation_episodes)
        ]
        discounts = np.ones(evaluation_episodes, dtype=float)
        active = np.ones(evaluation_episodes, dtype=bool)
        steps, action_entropy_sum = 0, 0.0
        try:
            while np.any(active):
                indices = np.flatnonzero(active)
                batch = np.asarray([observations[index] for index in indices], dtype=np.float32)
                if self.kl_temperature > 0.0:
                    probabilities = _batched_soft_gpi_probabilities(
                        self.agent, batch, weight, self.kl_temperature,
                    )
                    actions = np.asarray(
                        [
                            rngs[int(index)].choice(len(row), p=row)
                            for index, row in zip(indices, probabilities)
                        ],
                        dtype=int,
                    )
                    action_entropy_sum += float(np.sum(
                        -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)), axis=1)
                    ))
                else:
                    actions = _batched_gpi_actions(self.agent, batch, weight)
                for index, action in zip(indices, actions):
                    observation, reward, terminated, truncated, _ = environments[index].step(int(action))
                    returns[index] += discounts[index] * np.asarray(reward, dtype=float)
                    discounts[index] *= self.gamma
                    observations[index] = np.asarray(observation, dtype=np.float32)
                    steps += 1
                    active[index] = not bool(terminated or truncated)
        finally:
            for environment in environments:
                environment.close()
        mean_action_entropy = (
            action_entropy_sum / steps if self.kl_temperature > 0.0 and steps else 0.0
        )
        return returns, returns.mean(axis=0), steps, mean_action_entropy

    def solve(self, request: SolverRequest) -> SolverResult:
        weights = np.asarray(request.weights, dtype=float)
        if weights.shape[1] != 3:
            raise ValueError("Minecart requires three-objective weights")
        sums = weights.sum(axis=1, keepdims=True)
        if np.any(sums <= 0.0):
            raise ValueError("each query weight must have positive sum")
        weights = weights / sums
        evaluation_episodes = (
            self.evaluation_episodes
            if request.inner_steps is None
            else int(request.inner_steps)
        )
        if evaluation_episodes < 1:
            raise ValueError("Minecart evaluation episodes must be positive")
        episode_returns, means, action_entropies, steps, slots = [], [], [], 0, []
        for weight in weights:
            raw, mean, used_steps, action_entropy = self._evaluate_weight(
                weight, evaluation_episodes,
            )
            episode_returns.append(raw)
            means.append(mean)
            action_entropies.append(action_entropy)
            steps += used_steps
            slots.append({
                "solution_success": bool(np.all(np.isfinite(raw))),
                "policy_query_weight": weight.tolist(),
                "initial_vector_return": mean.tolist(),
                "scalarized_vector_return": float(weight @ mean),
                "evaluation_episode_returns": raw.tolist(),
                "evaluation_seeds": [
                    self.evaluation_seed_base + episode
                    for episode in range(evaluation_episodes)
                ],
                "warm_start_used": False,
                "kl_temperature": self.kl_temperature,
                "mean_action_entropy": action_entropy,
                "frozen_conditioned_model": True,
            })
        self._solve_calls += 1
        count = len(weights)
        return SolverResult(
            decisions=weights.copy(),
            objectives=-np.asarray(means, dtype=float),
            work=WorkCounters(
                scalarized_solves=count,
                terminal_solves=count if request.terminal else 0,
                environment_steps=steps,
                auxiliary_evaluations=count * evaluation_episodes,
            ),
            diagnostics={
                "solver": "frozen_conditioned_gpi_query",
                "objective_orientation": "minimize_negative_discounted_return",
                "environment_provenance": provenance("minecart").__dict__,
                "gamma": self.gamma,
                "configured_evaluation_episodes": self.evaluation_episodes,
                "evaluation_episodes": evaluation_episodes,
                "action_selection": "kl_soft_gpi" if self.kl_temperature > 0.0 else "greedy_gpi",
                "kl_temperature": self.kl_temperature,
                "mean_action_entropy": float(np.mean(action_entropies)),
                "evaluation_seed_base": self.evaluation_seed_base,
                "common_random_evaluation_seeds": True,
                "training_work_included": False,
                "warm_starts_supported": False,
                "call_index": self._solve_calls - 1,
                "slots": slots,
            },
        )
