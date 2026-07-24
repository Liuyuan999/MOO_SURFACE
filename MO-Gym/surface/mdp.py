"""Exact tabular models (S, A, P, r_vec) for MO-Gymnasium grid-worlds.

There is no `env.P` in MO-Gymnasium (the envs are pure simulators), so we reconstruct
the model by BFS-enumerating reachable states and re-implementing each env's transition
from the attributes it exposes on `.unwrapped` (map / tree / maze, action deltas, etc.).
All terminal ("done") transitions are routed to a single absorbing sink with zero future
reward; each reward is credited on the transition into the sink, so V_root = gamma^{steps-1} *
terminal_reward. This matches the shipped `pareto_front(gamma)` for fruit-tree and DST, but is a
factor of gamma smaller than mo-gymnasium's resource-gathering `pareto_front` (which over-discounts
by one step, gamma^{steps}); our returns match the true RG env rollout, and shipped PFs are used
only for context, never in the reported coverage metrics.

Each `build_*` returns an :class:`MDP`. A per-env `step_fn(state, action)` returns a list of
`(prob, next_state_or_None, reward_vec, done)` outcomes; `done` or `next_state is None`
routes to the sink.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

Outcome = Tuple[float, Optional[tuple], np.ndarray, bool]


@dataclass
class MDP:
    name: str
    P: List[sp.csr_matrix]      # A transition matrices, each (n, n), row-stochastic
    R: np.ndarray               # (n, A, M) expected immediate vector reward
    start: int                  # index of the (single) start state
    sink: int                   # index of the absorbing terminal state
    gamma: float
    M: int
    A: int
    n: int
    states: list = field(repr=False)   # index -> state label (sink has no label)

    def scalar_reward(self, w: np.ndarray) -> np.ndarray:
        """Return the (n, A) scalarized reward r_w(s,a) = sum_m w_m R[s,a,m]."""
        return self.R @ np.asarray(w, dtype=np.float64)


def enumerate_mdp(
    start: tuple,
    n_actions: int,
    M: int,
    step_fn: Callable[[tuple, int], List[Outcome]],
    gamma: float,
    name: str,
) -> MDP:
    """BFS-enumerate reachable states and assemble the sparse model with an absorbing sink."""
    index = {start: 0}
    order = [start]
    dq = deque([start])
    while dq:
        s = dq.popleft()
        for a in range(n_actions):
            for (_p, ns, _r, done) in step_fn(s, a):
                if not done and ns is not None and ns not in index:
                    index[ns] = len(order)
                    order.append(ns)
                    dq.append(ns)

    n = len(order) + 1          # + absorbing sink
    sink = n - 1
    R = np.zeros((n, n_actions, M), dtype=np.float64)
    rows: List[List[int]] = [[] for _ in range(n_actions)]
    cols: List[List[int]] = [[] for _ in range(n_actions)]
    data: List[List[float]] = [[] for _ in range(n_actions)]

    for s in order:
        si = index[s]
        for a in range(n_actions):
            for (p, ns, r, done) in step_fn(s, a):
                tgt = sink if (done or ns is None) else index[ns]
                rows[a].append(si)
                cols[a].append(tgt)
                data[a].append(float(p))
                R[si, a, :] += float(p) * np.asarray(r, dtype=np.float64)
    for a in range(n_actions):            # sink self-loops, zero reward
        rows[a].append(sink)
        cols[a].append(sink)
        data[a].append(1.0)

    P = [sp.csr_matrix((data[a], (rows[a], cols[a])), shape=(n, n)) for a in range(n_actions)]
    # sanity: rows are stochastic
    for a in range(n_actions):
        rs = np.asarray(P[a].sum(axis=1)).ravel()
        assert np.allclose(rs, 1.0), f"{name}: action {a} rows not stochastic (max dev {np.abs(rs-1).max():.2e})"
    return MDP(name=name, P=P, R=R, start=index[start], sink=sink, gamma=gamma,
               M=M, A=n_actions, n=n, states=order)


# --------------------------------------------------------------------------- #
# Per-environment builders (read dynamics from the unwrapped env, reimplement step)
# --------------------------------------------------------------------------- #
def build_resource_gathering(env, gamma: float = 0.96) -> MDP:
    """M=3: [enemy(-1 if killed), gold delivered home, gem delivered home]. 10% death at E cells."""
    u = env.unwrapped
    grid = u.map
    dirs = u.dir
    size = grid.shape[0]
    start = (int(u.initial_pos[0]), int(u.initial_pos[1]), 0, 0)

    def step_fn(state, a):
        r, c, g, m = state
        dr, dc = int(dirs[a][0]), int(dirs[a][1])
        nr, nc = r + dr, c + dc
        if not (0 <= nr < size and 0 <= nc < size):
            nr, nc = r, c
        cell = grid[nr][nc]
        ng, nm = g, m
        if cell == "R1":
            ng = 1
        elif cell == "R2":
            nm = 1
        if cell in ("E1", "E2"):
            return [(0.1, None, [-1.0, 0.0, 0.0], True),
                    (0.9, (nr, nc, ng, nm), [0.0, 0.0, 0.0], False)]
        if cell == "H":
            return [(1.0, None, [0.0, float(g), float(m)], True)]
        return [(1.0, (nr, nc, ng, nm), [0.0, 0.0, 0.0], False)]

    return enumerate_mdp(start, 4, 3, step_fn, gamma, "resource-gathering")


def build_fruit_tree(env, gamma: float = 0.99) -> MDP:
    """M=6: nutrients at the reached leaf of a full binary tree (depth d). Deterministic."""
    u = env.unwrapped
    depth = int(u.tree_depth)
    tree = np.asarray(u.tree, dtype=np.float64)   # (2^{d+1}-1, 6)
    start = (0, 0)

    def leaf_value(row, idx):
        node = int(2 ** row - 1) + idx
        return tree[node]

    def step_fn(state, a):
        row, idx = state
        nrow = row + 1
        nidx = 2 * idx + (1 if a == 1 else 0)     # 0=left, 1=right
        val = leaf_value(nrow, nidx)
        done = (nrow == depth)
        if done:
            return [(1.0, None, list(val), True)]
        return [(1.0, (nrow, nidx), [0.0] * 6, False)]

    return enumerate_mdp(start, 2, 6, step_fn, gamma, "fruit-tree")


def build_four_room(env, gamma: float = 0.95) -> MDP:
    """M=3: collect three shape types; goal gives [1,1,1]. Deterministic. Use a reduced maze."""
    u = env.unwrapped
    maze = u.maze
    H, W = maze.shape
    goal = u.goal
    occupied = u.occupied
    shape_ids = u.shape_ids          # {(r,c): id}
    all_shapes = u.all_shapes        # {"1":0,"2":1,"3":2}
    nsh = len(shape_ids)
    start = (tuple(u.initial[0]), tuple(0 for _ in range(nsh)))
    # LEFT,UP,RIGHT,DOWN = 0,1,2,3
    deltas = {0: (0, -1), 1: (-1, 0), 2: (0, 1), 3: (1, 0)}

    def step_fn(state, a):
        (r, c), collected = state
        dr, dc = deltas[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in occupied:
            return [(1.0, ((r, c), collected), [0.0, 0.0, 0.0], False)]   # blocked -> stay
        if (nr, nc) == goal:
            return [(1.0, None, [1.0, 1.0, 1.0], True)]
        if (nr, nc) in shape_ids:
            sid = shape_ids[(nr, nc)]
            if collected[sid] == 1:
                return [(1.0, ((nr, nc), collected), [0.0, 0.0, 0.0], False)]
            new = list(collected)
            new[sid] = 1
            rew = [0.0, 0.0, 0.0]
            rew[all_shapes[maze[nr, nc]]] = 1.0
            return [(1.0, ((nr, nc), tuple(new)), rew, False)]
        return [(1.0, ((nr, nc), collected), [0.0, 0.0, 0.0], False)]

    return enumerate_mdp(start, 4, 3, step_fn, gamma, "four-room")


def build_dst(env, gamma: float = 0.98) -> MDP:
    """M=2 (sanity): [treasure value, time(-1/step)]. Deterministic. Terminal on a treasure cell."""
    u = env.unwrapped
    sea = np.asarray(u.sea_map, dtype=np.float64)
    dirs = u.dir
    Rn, Cn = sea.shape
    start = (0, 0)

    def valid(nr, nc):
        return 0 <= nr < Rn and 0 <= nc < Cn and sea[nr, nc] != -10

    def step_fn(state, a):
        r, c = state
        dr, dc = int(dirs[a][0]), int(dirs[a][1])
        nr, nc = r + dr, c + dc
        if not valid(nr, nc):
            nr, nc = r, c
        val = sea[nr, nc]
        done = not (val == 0 or val == -10)
        treasure = float(val) if done else 0.0
        rew = [treasure, -1.0]
        if done:
            return [(1.0, None, rew, True)]
        return [(1.0, (nr, nc), rew, False)]

    return enumerate_mdp(start, 4, 2, step_fn, gamma, "deep-sea-treasure")
