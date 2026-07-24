"""Environment registry: construct MO-Gymnasium grid-worlds and their exact tabular MDPs.

The three headline environments (M>=3) plus the M=2 DST sanity check. Four-room uses a
reduced maze (fewer collectibles) so the 2^{#shape-cells} state factor stays tractable while
preserving the four-room topology and all three objectives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from . import mdp as _mdp


@dataclass
class EnvSpec:
    key: str
    display: str
    M: int
    gamma: float
    build: Callable[[], _mdp.MDP]
    obj_labels: List[str]
    shipped_pf: Optional[Callable[[float], List[np.ndarray]]] = field(default=None)


def reduced_four_room_maze(per_type: int = 2) -> np.ndarray:
    """Full four-room MAZE with only `per_type` cells kept per shape type (others blanked)."""
    from mo_gymnasium.envs.four_room.four_room import MAZE

    maze = MAZE.copy()
    counts = {"1": 0, "2": 0, "3": 0}
    for r in range(maze.shape[0]):
        for c in range(maze.shape[1]):
            ch = maze[r, c]
            if ch in counts:
                counts[ch] += 1
                if counts[ch] > per_type:
                    maze[r, c] = " "
    return maze


def _make_resource_gathering(gamma: float) -> _mdp.MDP:
    import mo_gymnasium as mo_gym

    env = mo_gym.make("resource-gathering-v0")
    return _mdp.build_resource_gathering(env, gamma=gamma)


def _make_fruit_tree(gamma: float, depth: int = 6) -> _mdp.MDP:
    import mo_gymnasium as mo_gym

    env = mo_gym.make("fruit-tree-v0", depth=depth)
    return _mdp.build_fruit_tree(env, gamma=gamma)


def _make_four_room(gamma: float, per_type: int = 2) -> _mdp.MDP:
    from mo_gymnasium.envs.four_room.four_room import FourRoom

    env = FourRoom(maze=reduced_four_room_maze(per_type=per_type))
    return _mdp.build_four_room(env, gamma=gamma)


def _make_dst(gamma: float) -> _mdp.MDP:
    import mo_gymnasium as mo_gym

    env = mo_gym.make("deep-sea-treasure-v0")
    return _mdp.build_dst(env, gamma=gamma)


def _shipped_pf(env_id: str, depth: Optional[int] = None):
    def _f(gamma: float):
        import mo_gymnasium as mo_gym

        if depth is not None:
            env = mo_gym.make(env_id, depth=depth)
        else:
            env = mo_gym.make(env_id)
        return env.unwrapped.pareto_front(gamma)

    return _f


def get_spec(key: str, **kw) -> EnvSpec:
    """Return the EnvSpec for `key`. Optional overrides: gamma, depth, per_type."""
    if key == "resource-gathering":
        gamma = kw.get("gamma", 0.96)
        return EnvSpec(key, "Resource Gathering", 3, gamma,
                       lambda: _make_resource_gathering(gamma),
                       ["enemy", "gold", "gem"], _shipped_pf("resource-gathering-v0"))
    if key == "fruit-tree":
        gamma = kw.get("gamma", 0.99)
        depth = kw.get("depth", 6)
        return EnvSpec(key, f"Fruit Tree (d={depth})", 6, gamma,
                       lambda: _make_fruit_tree(gamma, depth),
                       ["protein", "carbs", "fats", "vitamins", "minerals", "water"],
                       _shipped_pf("fruit-tree-v0", depth=depth))
    if key == "four-room":
        gamma = kw.get("gamma", 0.95)
        per_type = kw.get("per_type", 2)
        return EnvSpec(key, "Four Room", 3, gamma,
                       lambda: _make_four_room(gamma, per_type),
                       ["blue", "green", "red"], None)
    if key == "deep-sea-treasure":
        gamma = kw.get("gamma", 0.98)
        return EnvSpec(key, "Deep Sea Treasure", 2, gamma,
                       lambda: _make_dst(gamma),
                       ["treasure", "time"], _shipped_pf("deep-sea-treasure-v0"))
    raise KeyError(f"unknown env key {key!r}")


ALL_KEYS = ["fruit-tree", "resource-gathering", "four-room", "deep-sea-treasure"]
