"""GPU-batched policy-logit problem for MO-Gym population baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from pymoo.core.problem import Problem

from surface.api.problem import ProblemSpec
from surface.benchmarks.mogym.tabular import TabularMOMDP
from surface.solvers.mdp_policy import evaluate_policy

Array = np.ndarray


class _TorchPolicyLogitProblem(Problem):
    def __init__(
        self, model: TabularMOMDP, *, logit_bound: float,
        device: str, batch_size: int,
    ) -> None:
        if logit_bound <= 0.0 or batch_size < 1:
            raise ValueError("logit bound and batch size must be positive")
        selected = torch.device(device)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA policy-logit evaluation requested but unavailable")
        self.model = model
        self.device = selected
        self.batch_size = batch_size
        self.active_states = np.asarray([
            state for state in range(len(model.transitions))
            if state != model.terminal_state
        ], dtype=int)
        self.actions = model.transitions.shape[1]
        self._transitions = torch.as_tensor(
            model.transitions, dtype=torch.float64, device=selected,
        )
        self._rewards = torch.as_tensor(
            model.rewards, dtype=torch.float64, device=selected,
        )
        super().__init__(
            n_var=len(self.active_states) * self.actions,
            n_obj=model.objectives,
            n_ieq_constr=0,
            xl=-float(logit_bound),
            xu=float(logit_bound),
        )

    def decode(self, decisions: Array) -> Array:
        values = np.atleast_2d(np.asarray(decisions, dtype=float))
        if values.shape[1] != self.n_var:
            raise ValueError("policy-logit decision dimension mismatch")
        logits = values.reshape(len(values), len(self.active_states), self.actions)
        logits = logits - logits.max(axis=2, keepdims=True)
        active = np.exp(logits)
        active /= active.sum(axis=2, keepdims=True)
        policies = np.full(
            (len(values), len(self.model.transitions), self.actions),
            1.0 / self.actions,
        )
        policies[:, self.active_states] = active
        return policies

    def _evaluate(self, decisions, out, *args, **kwargs):
        values = np.atleast_2d(np.asarray(decisions, dtype=float))
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                logits = torch.as_tensor(
                    values[start:start + self.batch_size],
                    dtype=torch.float64,
                    device=self.device,
                ).reshape(-1, len(self.active_states), self.actions)
                active = torch.softmax(logits, dim=2)
                policies = torch.full(
                    (len(active), len(self.model.transitions), self.actions),
                    1.0 / self.actions,
                    dtype=torch.float64,
                    device=self.device,
                )
                policies[:, self.active_states] = active
                transitions = torch.einsum(
                    "bsa,sat->bst", policies, self._transitions,
                )
                rewards = torch.einsum("bsa,sao->bso", policies, self._rewards)
                identity = torch.eye(
                    len(self.model.transitions), dtype=torch.float64,
                    device=self.device,
                ).expand(len(active), -1, -1)
                values_batch = torch.linalg.solve(
                    identity - self.model.discount * transitions, rewards,
                )
                outputs.append(-values_batch[:, self.model.initial_state].cpu().numpy())
        out["F"] = np.concatenate(outputs, axis=0)


@dataclass(frozen=True)
class MOGymPolicyLogitProblem:
    """Pymoo-compatible stationary-policy problem with exact GPU evaluation."""

    raw_problem: _TorchPolicyLogitProblem
    spec: ProblemSpec

    @classmethod
    def create(
        cls,
        model: TabularMOMDP,
        *,
        logit_bound: float = 6.0,
        device: str = "cuda",
        batch_size: int = 256,
    ) -> "MOGymPolicyLogitProblem":
        return cls(
            raw_problem=_TorchPolicyLogitProblem(
                model,
                logit_bound=logit_bound,
                device=device,
                batch_size=batch_size,
            ),
            spec=ProblemSpec(
                name=f"{model.name}_policy_logits",
                family="mogym_finite_mdp_policy",
                objective_senses=("min",) * model.objectives,
                formulation_source=model.formulation_source,
                implementation_status="manuscript_exact_policy_logit_problem",
                reference_source="independent exact policy evaluation",
                notes="Stationary softmax policy logits bounded symmetrically.",
            ),
        )

    @property
    def n_var(self) -> int:
        return int(self.raw_problem.n_var)

    @property
    def lower_bounds(self) -> Array:
        return np.asarray(self.raw_problem.xl, dtype=float)

    @property
    def upper_bounds(self) -> Array:
        return np.asarray(self.raw_problem.xu, dtype=float)

    def decode(self, decisions: Array) -> Array:
        return self.raw_problem.decode(decisions)

    def evaluate(self, decisions: Array) -> Array:
        values = np.atleast_2d(np.asarray(decisions, dtype=float))
        return np.asarray(self.raw_problem.evaluate(values), dtype=float)

    def verify(self, decisions: Array, *, samples: int = 3) -> float:
        values = np.atleast_2d(np.asarray(decisions, dtype=float))
        policies = self.decode(values[:samples])
        independent = np.asarray([
            -evaluate_policy(self.raw_problem.model, policy).initial_return
            for policy in policies
        ])
        evaluated = self.evaluate(values[:samples])
        return float(np.max(np.abs(independent - evaluated)))
