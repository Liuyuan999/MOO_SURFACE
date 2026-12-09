"""Exact finite-MDP adapters for pinned MO-Gymnasium grid environments."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path

import numpy as np

from surface.benchmarks.mogym.adapter import make_environment, provenance

Array = np.ndarray


@dataclass(frozen=True)
class TabularMOMDP:
    """Finite discounted vector-reward MDP with one absorbing terminal state."""

    name: str
    transitions: Array
    rewards: Array
    initial_state: int
    terminal_state: int
    state_labels: Array
    known_pareto_front: Array
    discount: float
    source_file: str
    source_sha256: str
    formulation_source: str

    def __post_init__(self) -> None:
        transitions = np.asarray(self.transitions, dtype=float)
        rewards = np.asarray(self.rewards, dtype=float)
        labels = np.asarray(self.state_labels, dtype=int)
        front = np.asarray(self.known_pareto_front, dtype=float)
        if transitions.ndim != 3 or transitions.shape[0] != transitions.shape[2]:
            raise ValueError("transitions must have shape (states, actions, states)")
        states, actions, _ = transitions.shape
        if rewards.ndim != 3 or rewards.shape[:2] != (states, actions):
            raise ValueError("rewards must have shape (states, actions, objectives)")
        if labels.ndim != 2 or len(labels) != states:
            raise ValueError("state_labels must align with states")
        if front.ndim != 2 or front.shape[1] != rewards.shape[2] or len(front) == 0:
            raise ValueError("known Pareto front must be a nonempty objective matrix")
        if not np.all(np.isfinite(transitions)) or np.any(transitions < 0.0):
            raise ValueError("transition probabilities must be finite and nonnegative")
        if not np.allclose(transitions.sum(axis=2), 1.0, atol=1e-12):
            raise ValueError("transition rows must sum to one")
        if not np.all(np.isfinite(rewards)) or not np.all(np.isfinite(front)):
            raise ValueError("rewards and known front must be finite")
        if not 0 <= self.initial_state < states or not 0 <= self.terminal_state < states:
            raise ValueError("invalid initial or terminal state")
        if not 0.0 <= self.discount < 1.0:
            raise ValueError("discount must lie in [0,1)")
        object.__setattr__(self, "transitions", transitions)
        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "state_labels", labels)
        object.__setattr__(self, "known_pareto_front", front)

    @property
    def objectives(self) -> int:
        return int(self.rewards.shape[2])

    @property
    def behavior_policy(self) -> Array:
        return np.full(self.transitions.shape[:2], 1.0 / self.transitions.shape[1])


def _source_identity(environment) -> tuple[str, str]:
    source = Path(inspect.getsourcefile(type(environment)) or "").resolve()
    if not source.is_file():
        raise RuntimeError("official MO-Gymnasium environment source is unavailable")
    return str(source), hashlib.sha256(source.read_bytes()).hexdigest()


def _deep_sea_treasure(discount: float) -> TabularMOMDP:
    wrapped = make_environment("deep_sea_treasure")
    environment = wrapped.unwrapped
    try:
        water = []
        for row in range(environment.sea_map.shape[0]):
            for column in range(environment.sea_map.shape[1]):
                position = np.array((row, column), dtype=np.int32)
                if environment._is_valid_state(position) and environment._get_map_value(position) == 0:
                    water.append((row, column))
        lookup = {state: index for index, state in enumerate(water)}
        terminal = len(water)
        states, actions, objectives = terminal + 1, environment.action_space.n, 2
        transitions = np.zeros((states, actions, states), dtype=float)
        rewards = np.zeros((states, actions, objectives), dtype=float)
        for state, position_tuple in enumerate(water):
            position = np.asarray(position_tuple, dtype=np.int32)
            for action in range(actions):
                candidate = position + environment.dir[action]
                destination = candidate if environment._is_valid_state(candidate) else position
                treasure = float(environment._get_map_value(destination))
                rewards[state, action, 1] = -1.0
                if treasure not in {0.0, -10.0}:
                    rewards[state, action, 0] = treasure
                    transitions[state, action, terminal] = 1.0
                else:
                    transitions[state, action, lookup[tuple(map(int, destination))]] = 1.0
        transitions[terminal, :, terminal] = 1.0
        labels = np.full((states, 4), -1, dtype=int)
        labels[:terminal, :2] = np.asarray(water, dtype=int)
        source_file, source_sha256 = _source_identity(environment)
        initial = lookup[tuple(map(int, environment.reset(seed=0)[0]))]
        front = np.asarray(environment.pareto_front(discount), dtype=float)
        source = provenance("deep_sea_treasure")
        return TabularMOMDP(
            name="deep_sea_treasure",
            transitions=transitions,
            rewards=rewards,
            initial_state=initial,
            terminal_state=terminal,
            state_labels=labels,
            known_pareto_front=front,
            discount=discount,
            source_file=source_file,
            source_sha256=source_sha256,
            formulation_source=f"{source.package}=={source.package_version}:{source.environment_id}",
        )
    finally:
        wrapped.close()


def _resource_gathering(discount: float) -> TabularMOMDP:
    wrapped = make_environment("resource_gathering")
    environment = wrapped.unwrapped
    try:
        labels_list = [
            (row, column, gold, gem)
            for row in range(environment.size)
            for column in range(environment.size)
            for gold in (0, 1)
            for gem in (0, 1)
        ]
        lookup = {state: index for index, state in enumerate(labels_list)}
        terminal = len(labels_list)
        states, actions, objectives = terminal + 1, environment.action_space.n, 3
        transitions = np.zeros((states, actions, states), dtype=float)
        rewards = np.zeros((states, actions, objectives), dtype=float)
        for state, (row, column, gold, gem) in enumerate(labels_list):
            position = np.array((row, column), dtype=np.int32)
            for action in range(actions):
                candidate = position + environment.dir[action]
                destination = candidate if environment.is_valid_state(candidate) else position
                cell = str(environment.get_map_value(destination))
                next_gold = int(gold or cell == "R1")
                next_gem = int(gem or cell == "R2")
                if cell in {"E1", "E2"}:
                    transitions[state, action, terminal] = 0.1
                    transitions[state, action, lookup[(*map(int, destination), next_gold, next_gem)]] = 0.9
                    rewards[state, action, 0] = -0.1
                elif cell == "H":
                    transitions[state, action, terminal] = 1.0
                    rewards[state, action, 1:] = (next_gold, next_gem)
                else:
                    transitions[state, action, lookup[(*map(int, destination), next_gold, next_gem)]] = 1.0
        transitions[terminal, :, terminal] = 1.0
        labels = np.full((states, 4), -1, dtype=int)
        labels[:terminal] = np.asarray(labels_list, dtype=int)
        initial_label = (*map(int, environment.initial_pos), 0, 0)
        source_file, source_sha256 = _source_identity(environment)
        front = np.asarray(environment.pareto_front(discount), dtype=float)
        source = provenance("resource_gathering")
        return TabularMOMDP(
            name="resource_gathering",
            transitions=transitions,
            rewards=rewards,
            initial_state=lookup[initial_label],
            terminal_state=terminal,
            state_labels=labels,
            known_pareto_front=front,
            discount=discount,
            source_file=source_file,
            source_sha256=source_sha256,
            formulation_source=f"{source.package}=={source.package_version}:{source.environment_id}",
        )
    finally:
        wrapped.close()



def _fruit_tree(discount: float) -> TabularMOMDP:
    """Build the exact finite-horizon binary-tree MDP used by Fruit Tree."""
    wrapped = make_environment("fruit_tree")
    environment = wrapped.unwrapped
    try:
        depth = int(environment.tree_depth)
        decision_nodes = 2**depth - 1
        terminal = decision_nodes
        states = decision_nodes + 1
        actions = int(environment.action_space.n)
        objectives = int(environment.reward_dim)
        transitions = np.zeros((states, actions, states), dtype=float)
        rewards = np.zeros((states, actions, objectives), dtype=float)
        labels = np.full((states, 2), -1, dtype=int)
        for node in range(decision_nodes):
            row, position = map(int, environment.ind_to_state(node))
            labels[node] = (row, position)
            for action in range(actions):
                child_position = 2 * position + action
                child_index = 2 ** (row + 1) - 1 + child_position
                if row + 1 == depth:
                    transitions[node, action, terminal] = 1.0
                    rewards[node, action] = np.asarray(
                        environment.tree[child_index], dtype=float,
                    )
                else:
                    transitions[node, action, child_index] = 1.0
        transitions[terminal, :, terminal] = 1.0
        source_file, source_sha256 = _source_identity(environment)
        source = provenance("fruit_tree")
        return TabularMOMDP(
            name="fruit_tree",
            transitions=transitions,
            rewards=rewards,
            initial_state=0,
            terminal_state=terminal,
            state_labels=labels,
            known_pareto_front=np.asarray(environment.pareto_front(discount), dtype=float),
            discount=discount,
            source_file=source_file,
            source_sha256=source_sha256,
            formulation_source=f"{source.package}=={source.package_version}:{source.environment_id}",
        )
    finally:
        wrapped.close()
def make_tabular_momdp(name: str, *, discount: float) -> TabularMOMDP:
    """Build an exact tabular model from the pinned official formulation."""
    if name == "deep_sea_treasure":
        return _deep_sea_treasure(discount)
    if name == "resource_gathering":
        return _resource_gathering(discount)
    if name == "fruit_tree":
        return _fruit_tree(discount)
    raise KeyError(f"no certified finite-MDP adapter for {name}")
