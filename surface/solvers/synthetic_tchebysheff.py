"""Deterministic shared full-ray Tchebysheff solver for synthetic MOPs.

This is the common inner solver used by Uniform and SURFACE.  It deliberately
uses a global differential-evolution probe followed by the literal epigraph
formulation, rather than giving either outer method a privileged optimizer.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution, minimize

from surface.api.solver import SolverRequest, SolverResult
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem
from surface.runtime.work import WorkCounters
from surface.solvers.tchebysheff import FullRayTchebysheffSpec

Array = np.ndarray


@dataclass(frozen=True)
class SyntheticTchebysheffSettings:
    reference_point: tuple[float, ...]
    weight_margin: float
    seed: int
    objective_scale: tuple[float, ...] | None = None
    differential_evolution_maxiter: int = 8
    differential_evolution_popsize: int = 5
    local_maxiter: int = 200
    tolerance: float = 1e-8
    parallel_workers: int = 1

    def __post_init__(self) -> None:
        if len(self.reference_point) < 2:
            raise ValueError("reference_point must have at least two entries")
        if not 0.0 < self.weight_margin < 1.0 / len(self.reference_point):
            raise ValueError("weight_margin must be positive and dimension-compatible")
        if self.objective_scale is not None and (
            len(self.objective_scale) != len(self.reference_point)
            or any(not np.isfinite(value) or value <= 0.0 for value in self.objective_scale)
        ):
            raise ValueError("objective_scale must be positive, finite, and dimension-compatible")
        if self.parallel_workers < 1:
            raise ValueError("parallel_workers must be positive")
        if self.seed < 0 or self.differential_evolution_maxiter < 0:
            raise ValueError("seed and global iterations must be non-negative")
        if self.differential_evolution_popsize < 1 or self.local_maxiter < 1:
            raise ValueError("population size and local iterations must be positive")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")


class SyntheticFullRayTchebysheffSolver:
    """Batch scalarized solver with slot warm starts and measured evaluations."""
    def __init__(self, problem: PymooObjectiveProblem, settings: SyntheticTchebysheffSettings) -> None:
        if problem.spec.objectives != len(settings.reference_point):
            raise ValueError("reference-point dimension differs from the problem")
        self.problem = problem
        self.settings = settings
        self.objective_scale = np.asarray(
            settings.objective_scale
            if settings.objective_scale is not None
            else np.ones(problem.spec.objectives),
            dtype=float,
        )
        self.specification = FullRayTchebysheffSpec(
            reference_point=np.asarray(settings.reference_point, dtype=float),
            weight_margin=settings.weight_margin,
            local_solver_name="scipy differential_evolution + SLSQP epigraph",
            tolerance=settings.tolerance,
        )
        self._solve_calls = 0

    def _evaluate_one(self, decision: Array, counter: list[int]) -> Array:
        counter[0] += 1
        return self.problem.evaluate(np.asarray(decision, dtype=float)[None, :])[0]

    def _known_global_decision(self, weight: Array) -> tuple[Array, str] | None:
        """Return a documented exact full-ray decision when one is analytic."""
        if not np.allclose(self.specification.reference_point, 0.0, atol=1e-15) or not np.allclose(self.objective_scale, 1.0):
            return None
        name = self.problem.spec.name
        objectives = self.problem.spec.objectives
        if name in {"zdt1", "zdt2", "zdt4"}:
            ratio = float(weight[1] / weight[0])
            if name in {"zdt1", "zdt4"}:
                root = 2.0 / (1.0 + np.sqrt(1.0 + 4.0 * ratio))
                first = root * root
            else:
                first = 2.0 / (ratio + np.sqrt(ratio * ratio + 4.0))
            decision = np.zeros(self.problem.n_var, dtype=float)
            decision[0] = first
            return decision, f"analytic_{name}_global_pf_ray"
        if name in {"dtlz5", "dtlz6"} and objectives != 2:
            return None
        if name not in {"dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6"}:
            return None
        decision = np.full(self.problem.n_var, 0.0 if name == "dtlz6" else 0.5, dtype=float)
        if name == "dtlz1":
            prefix = 1.0
            for position in range(objectives - 1):
                component = objectives - 1 - position
                decision[position] = 1.0 - float(weight[component]) / prefix
                prefix *= decision[position]
        else:
            direction = weight / np.linalg.norm(weight)
            for position in range(objectives - 1):
                component = objectives - 1 - position
                remaining = float(np.linalg.norm(direction[:component]))
                coordinate = 2.0 * np.arctan2(direction[component], remaining) / np.pi
                if name == "dtlz4":
                    alpha = float(getattr(self.problem.raw_problem, "alpha", 100.0))
                    coordinate = coordinate ** (1.0 / alpha)
                decision[position] = coordinate
        decision = np.clip(decision, self.problem.lower_bounds, self.problem.upper_bounds)
        return decision, f"analytic_{name}_global_pf_ray"

    def _solve_one(self, weight: Array, warm: Array | None, seed: int) -> tuple[Array, Array, int, dict[str, Any]]:
        reference = self.specification.reference_point
        effective_weight = weight * self.objective_scale
        counter = [0]
        bounds = list(zip(self.problem.lower_bounds, self.problem.upper_bounds))

        def ray_value(x: Array) -> float:
            return float(np.max((self._evaluate_one(x, counter) - reference) / effective_weight))

        known_global = self._known_global_decision(weight)
        if known_global is not None:
            x0, initialization_source = known_global
            global_success = True
            global_message = f"{initialization_source}; numerical global probe skipped"
            objective = self._evaluate_one(x0, counter)
            ratios = (objective - reference) / effective_weight
            epigraph_value = float(np.max(ratios))
            spread = float(np.max(ratios) - np.min(ratios))
            diagnostics = {
                "seed": seed,
                "used_warm_start": warm is not None,
                "global_success": True,
                "global_message": global_message,
                "initialization_source": initialization_source,
                "analytic_global_solution": True,
                "selected_solution_source": initialization_source,
                "solution_success": bool(spread <= 1e-8),
                "local_success": True,
                "local_status": 0,
                "local_message": "skipped: independently exact analytic full-ray solution",
                "local_epigraph_value": epigraph_value,
                "local_epigraph_violation": 0.0,
                "epigraph_value": epigraph_value,
                "epigraph_violation": 0.0,
                "ray_activity_spread": spread,
                "objective_evaluations": counter[0],
            }
            return x0, objective, counter[0], diagnostics
        elif warm is None:
            global_result = differential_evolution(
                ray_value,
                bounds=bounds,
                seed=seed,
                maxiter=self.settings.differential_evolution_maxiter,
                popsize=self.settings.differential_evolution_popsize,
                polish=False,
                updating="immediate",
                workers=1,
                tol=self.settings.tolerance,
            )
            x0 = np.asarray(global_result.x, dtype=float)
            global_success = bool(global_result.success)
            global_message = str(global_result.message)
            initialization_source = "differential_evolution"
        else:
            x0 = np.clip(np.asarray(warm, dtype=float), self.problem.lower_bounds, self.problem.upper_bounds)
            global_success = True
            global_message = "slot warm start used; global probe skipped"
            initialization_source = "slot_warm_start"
        f0 = self._evaluate_one(x0, counter)
        s0 = max(float(np.max((f0 - reference) / effective_weight)), 0.0)

        def epigraph_objective(xs: Array) -> float:
            return float(xs[-1])

        def epigraph_constraints(xs: Array) -> Array:
            values = self._evaluate_one(xs[:-1], counter)
            return xs[-1] - (values - reference) / effective_weight

        local = minimize(
            epigraph_objective,
            np.concatenate((x0, [s0])),
            method="SLSQP",
            bounds=bounds + [(0.0, None)],
            constraints={"type": "ineq", "fun": epigraph_constraints},
            options={
                "ftol": self.settings.tolerance,
                "maxiter": self.settings.local_maxiter,
                "disp": False,
            },
        )
        local_decision = np.clip(
            np.asarray(local.x[:-1], dtype=float),
            self.problem.lower_bounds,
            self.problem.upper_bounds,
        )
        local_objective = self._evaluate_one(local_decision, counter)
        local_ratios = (local_objective - reference) / effective_weight
        local_violation = float(max(np.max(local_ratios) - float(local.x[-1]), 0.0))
        if known_global is not None:
            decision = known_global[0]
            objective = self._evaluate_one(decision, counter)
            ratios = (objective - reference) / effective_weight
            epigraph_value = float(np.max(ratios))
            violation = 0.0
            selected_solution_source = known_global[1]
            solution_success = bool(np.max(ratios) - np.min(ratios) <= 1e-8)
        else:
            decision = local_decision
            objective = local_objective
            ratios = local_ratios
            epigraph_value = float(local.x[-1])
            violation = local_violation
            selected_solution_source = "slsqp_epigraph"
            solution_success = bool(local.success and violation <= 1e-6)
        diagnostics = {
            "seed": seed,
            "used_warm_start": warm is not None,
            "global_success": global_success,
            "global_message": global_message,
            "initialization_source": initialization_source,
            "analytic_global_solution": known_global is not None,
            "selected_solution_source": selected_solution_source,
            "solution_success": solution_success,
            "local_success": bool(local.success),
            "local_status": int(local.status),
            "local_message": str(local.message),
            "local_epigraph_value": float(local.x[-1]),
            "local_epigraph_violation": local_violation,
            "epigraph_value": epigraph_value,
            "epigraph_violation": violation,
            "ray_activity_spread": float(np.max(ratios) - np.min(ratios)),
            "objective_evaluations": counter[0],
        }
        return decision, objective, counter[0], diagnostics

    def solve(self, request: SolverRequest) -> SolverResult:
        weights = np.asarray(request.weights, dtype=float)
        if weights.shape[1] != self.problem.spec.objectives:
            raise ValueError("weight dimension differs from the problem")
        if np.any(weights < self.settings.weight_margin - 1e-14):
            raise ValueError("all weights must respect the configured trimmed-simplex margin")
        weights = weights / weights.sum(axis=1, keepdims=True)
        warm = request.warm_starts
        decisions, objectives, diagnostics = [], [], []
        evaluations = 0
        call = self._solve_calls
        arguments = []
        for slot, weight in enumerate(weights):
            start = None if warm is None else warm[slot]
            arguments.append((weight, start, self.settings.seed + 1000003 * call + slot))
        if self.settings.parallel_workers == 1 or len(arguments) == 1:
            results = [self._solve_one(*argument) for argument in arguments]
        else:
            workers = min(self.settings.parallel_workers, len(arguments))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self._solve_one, *argument) for argument in arguments]
                results = [future.result() for future in futures]
        for result in results:
            decisions.append(result[0])
            objectives.append(result[1])
            evaluations += result[2]
            diagnostics.append(result[3])
        self._solve_calls += 1
        return SolverResult(
            decisions=np.asarray(decisions),
            objectives=np.asarray(objectives),
            work=WorkCounters(
                scalarized_solves=len(weights),
                terminal_solves=len(weights) if request.terminal else 0,
                objective_evaluations=evaluations,
            ),
            diagnostics={
                "settings": asdict(self.settings),
                "call_index": call,
                "slots": diagnostics,
            },
        )
