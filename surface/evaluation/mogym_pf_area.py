"""Independent PF-area evaluation for exact KL-regularized finite MOMDPs."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np
from pymoo.indicators.hv import HV
from scipy.linalg import solve as linear_solve
from scipy.stats import qmc

from surface.evaluation.common import smooth_uniformity, uniformity
from surface.benchmarks.mogym.tabular import TabularMOMDP
from surface.solvers.mdp import KLSoftValueIteration
from surface.solvers.mdp_policy import evaluate_policy

_REFERENCE_WORKER_STATE = None
Array = np.ndarray


@dataclass(frozen=True)
class SoftChartPoint:
    weight: Array
    policy: Array
    vector_return: Array
    affine_jacobian: Array
    area_factor: float
    bellman_residual: float
    policy_evaluation_residual: float


@dataclass(frozen=True)
class PFAreaReference:
    weights: Array
    vector_returns: Array
    area_factors: Array
    scramble_ids: Array
    bellman_residuals: Array
    policy_evaluation_residuals: Array
    samples_per_scramble: int
    scrambles: int
    seed: int


def exact_componentwise_return_bounds(
    model: TabularMOMDP, *, tolerance: float = 1e-12, max_iterations: int = 10_000,
) -> tuple[Array, Array, float]:
    """Exact feasible stationary-policy bounds by componentwise policy iteration."""
    if tolerance <= 0.0 or max_iterations < 1:
        raise ValueError("invalid return-bound policy-iteration settings")
    states, actions = model.transitions.shape[:2]
    identity = np.eye(states)
    bounds = []
    residuals = []
    for maximize in (False, True):
        values_by_objective = []
        for objective in range(model.objectives):
            policy_actions = np.zeros(states, dtype=int)
            values = np.zeros(states, dtype=float)
            for _ in range(max_iterations):
                transition = model.transitions[np.arange(states), policy_actions]
                reward = model.rewards[np.arange(states), policy_actions, objective]
                values = linear_solve(
                    identity - model.discount * transition,
                    reward,
                    assume_a="gen",
                    check_finite=False,
                )
                q_values = (
                    model.rewards[:, :, objective]
                    + model.discount * np.einsum(
                        "sat,t->sa", model.transitions, values,
                    )
                )
                current = q_values[np.arange(states), policy_actions]
                candidate = (
                    np.argmax(q_values, axis=1)
                    if maximize else np.argmin(q_values, axis=1)
                )
                proposed = q_values[np.arange(states), candidate]
                improve = (
                    proposed > current + tolerance
                    if maximize else proposed < current - tolerance
                )
                if not np.any(improve):
                    bellman = (
                        np.max(q_values, axis=1)
                        if maximize else np.min(q_values, axis=1)
                    )
                    residuals.append(float(np.max(np.abs(values - bellman))))
                    break
                policy_actions[improve] = candidate[improve]
            else:
                raise RuntimeError("componentwise return-bound policy iteration did not converge")
            values_by_objective.append(float(values[model.initial_state]))
        bounds.append(np.asarray(values_by_objective, dtype=float))
    lower, upper = bounds
    if np.any(upper <= lower):
        raise RuntimeError("componentwise feasible return bounds are degenerate")
    return lower, upper, max(residuals)


def environment_normalized_hypervolume(
    candidate_returns: Array,
    model: TabularMOMDP,
) -> dict:
    """HV in independent exact feasible-return coordinates."""
    candidates = np.asarray(candidate_returns, dtype=float)
    if candidates.ndim != 2 or candidates.shape[1] != model.objectives:
        raise ValueError("candidate returns do not match the environment")
    lower, upper, residual = exact_componentwise_return_bounds(model)
    span = upper - lower
    normalized = (candidates - lower) / span
    known = (np.asarray(model.known_pareto_front, dtype=float) - lower) / span
    outside = np.maximum.reduce((
        np.zeros_like(normalized),
        -normalized,
        normalized - 1.0,
    ))
    reference_point = np.full(model.objectives, 1.1)
    candidate_hv = float(HV(ref_point=reference_point)(1.0 - normalized))
    known_hv = float(HV(ref_point=reference_point)(1.0 - known))
    return {
        "hypervolume_normalized_environment_returns": candidate_hv,
        "known_pareto_front_hypervolume": known_hv,
        "normalized_hypervolume_gap_to_known_front": (
            known_hv - candidate_hv
        ) / max(abs(known_hv), 1e-15),
        "componentwise_return_lower_bounds": lower.tolist(),
        "componentwise_return_upper_bounds": upper.tolist(),
        "maximum_normalized_bound_violation": float(np.max(outside)),
        "return_bound_bellman_residual": float(residual),
        "normalization_source": "exact_componentwise_feasible_policy_return_bounds",
    }


def _simplex_sobol(objectives: int, samples: int, *, seed: int) -> Array:
    """Uniform Dirichlet samples generated from an independently scrambled Sobol net."""
    if samples < 1 or samples & (samples - 1):
        raise ValueError("samples per scramble must be a positive power of two")
    engine = qmc.Sobol(d=objectives, scramble=True, seed=seed)
    uniforms = np.clip(engine.random_base2(int(math.log2(samples))), 1e-15, 1.0)
    exponentials = -np.log(uniforms)
    return exponentials / exponentials.sum(axis=1, keepdims=True)



def fruit_tree_soft_chart_area_factors(
    model: TabularMOMDP,
    weights: Array,
    *,
    temperature: float,
) -> tuple[Array, Array, Array]:
    """Batched exact Fruit Tree chart, Jacobian, and area factor.

    The official Fruit Tree adapter is a deterministic finite binary tree.
    Backward differentiation of the soft Bellman recursion is algebraically
    equivalent to the general implicit evaluator but avoids one dense solve per
    queried weight.
    """
    if model.name != "fruit_tree" or temperature <= 0.0:
        raise ValueError("batched tree evaluator requires Fruit Tree and positive temperature")
    preferences = np.atleast_2d(np.asarray(weights, dtype=float))
    if preferences.shape[1] != model.objectives or np.any(preferences < 0.0):
        raise ValueError("weights do not match the Fruit Tree objective simplex")
    preferences = preferences / preferences.sum(axis=1, keepdims=True)
    batch, objectives = preferences.shape
    states, actions = model.transitions.shape[:2]
    terminal = int(model.terminal_state)
    if terminal != states - 1:
        raise ValueError("Fruit Tree terminal state must be last")
    children = np.argmax(model.transitions[:terminal], axis=2)
    probabilities = np.take_along_axis(
        model.transitions[:terminal], children[:, :, None], axis=2,
    )[:, :, 0]
    if not np.allclose(probabilities, 1.0):
        raise ValueError("Fruit Tree evaluator requires deterministic transitions")
    scalar_values = np.zeros((batch, states))
    scalar_derivatives = np.zeros((batch, states, objectives))
    vector_values = np.zeros((batch, states, objectives))
    vector_derivatives = np.zeros((batch, states, objectives, objectives))
    log_behavior = np.log(model.behavior_policy)
    for state in range(terminal - 1, -1, -1):
        destinations = children[state]
        reward = model.rewards[state]
        q_values = (
            preferences @ reward.T
            + model.discount * scalar_values[:, destinations]
        )
        logits = log_behavior[state][None, :] + q_values / temperature
        maximum = np.max(logits, axis=1, keepdims=True)
        exponential = np.exp(logits - maximum)
        policy = exponential / exponential.sum(axis=1, keepdims=True)
        scalar_values[:, state] = temperature * (
            maximum[:, 0] + np.log(exponential.sum(axis=1))
        )
        q_derivatives = (
            reward[None, :, :]
            + model.discount * scalar_derivatives[:, destinations, :]
        )
        scalar_derivatives[:, state, :] = np.einsum(
            "ba,baj->bj", policy, q_derivatives,
        )
        centered = q_derivatives - scalar_derivatives[:, state, None, :]
        policy_derivatives = policy[:, :, None] * centered / temperature
        return_by_action = (
            reward[None, :, :]
            + model.discount * vector_values[:, destinations, :]
        )
        vector_values[:, state, :] = np.einsum(
            "ba,bak->bk", policy, return_by_action,
        )
        vector_derivatives[:, state, :, :] = (
            np.einsum("baj,bak->bkj", policy_derivatives, return_by_action)
            + model.discount * np.einsum(
                "ba,bakj->bkj", policy,
                vector_derivatives[:, destinations, :, :],
            )
        )
    full_jacobian = vector_derivatives[:, model.initial_state, :, :]
    affine_jacobian = full_jacobian[:, :, :-1] - full_jacobian[:, :, [-1]]
    gram = np.einsum("bmi,bmj->bij", affine_jacobian, affine_jacobian)
    signs, log_determinants = np.linalg.slogdet(gram)
    area_factors = np.where(
        signs > 0.0, np.exp(0.5 * log_determinants), 0.0,
    )
    return (
        vector_values[:, model.initial_state, :],
        affine_jacobian,
        area_factors,
    )


def fruit_tree_soft_policies(
    model: TabularMOMDP,
    weights: Array,
    *,
    temperature: float,
) -> Array:
    """Return exact batched soft-optimal Fruit Tree policies."""
    if model.name != "fruit_tree" or temperature <= 0.0:
        raise ValueError("batched tree evaluator requires Fruit Tree and positive temperature")
    preferences = np.atleast_2d(np.asarray(weights, dtype=float))
    if preferences.shape[1] != model.objectives or np.any(preferences < 0.0):
        raise ValueError("weights do not match the Fruit Tree objective simplex")
    preferences = preferences / preferences.sum(axis=1, keepdims=True)
    batch = len(preferences)
    states, actions = model.transitions.shape[:2]
    terminal = int(model.terminal_state)
    children = np.argmax(model.transitions[:terminal], axis=2)
    scalar_values = np.zeros((batch, states))
    policies = np.empty((batch, states, actions))
    log_behavior = np.log(model.behavior_policy)
    for state in range(terminal - 1, -1, -1):
        destinations = children[state]
        q_values = (
            preferences @ model.rewards[state].T
            + model.discount * scalar_values[:, destinations]
        )
        logits = log_behavior[state][None, :] + q_values / temperature
        maximum = np.max(logits, axis=1, keepdims=True)
        exponential = np.exp(logits - maximum)
        policies[:, state, :] = exponential / exponential.sum(axis=1, keepdims=True)
        scalar_values[:, state] = temperature * (
            maximum[:, 0] + np.log(exponential.sum(axis=1))
        )
    policies[:, terminal, :] = model.behavior_policy[terminal]
    return policies

def soft_policy_chart_point(
    model: TabularMOMDP,
    weight: Array,
    *,
    temperature: float,
    tolerance: float = 1e-11,
    max_iterations: int = 100_000,
) -> SoftChartPoint:
    """Evaluate the regularized policy chart and its analytic weight derivative.

    The derivative follows from implicit differentiation of both the soft
    Bellman fixed point and the vector policy-evaluation equations. The final
    column of the weight simplex is eliminated, so ``affine_jacobian`` has
    shape ``(objectives, objectives - 1)``.
    """
    weights = np.asarray(weight, dtype=float)
    if weights.shape != (model.objectives,) or np.any(weights < 0.0):
        raise ValueError("weight must be a nonnegative objective vector")
    weights = weights / weights.sum()
    solved = KLSoftValueIteration(
        transitions=model.transitions,
        rewards=model.rewards,
        behavior_policy=model.behavior_policy,
        discount=model.discount,
        temperature=temperature,
        tolerance=tolerance,
        max_iterations=max_iterations,
    ).solve(weights)
    policy = solved.policy
    policy_transition = np.einsum("sa,sat->st", policy, model.transitions)
    policy_reward = np.einsum("sa,sao->so", policy, model.rewards)
    system = np.eye(len(policy_transition)) - model.discount * policy_transition

    # dV_j solves (I-gamma P_pi)dV_j = E_pi[r_j].
    value_derivatives = linear_solve(
        system, policy_reward, assume_a="gen", check_finite=False,
    )
    q_derivatives = model.rewards + model.discount * np.einsum(
        "sat,to->sao", model.transitions, value_derivatives,
    )
    centered_q_derivatives = q_derivatives - np.einsum(
        "sa,sao->so", policy, q_derivatives,
    )[:, None, :]
    policy_derivatives = policy[:, :, None] * centered_q_derivatives / temperature

    vector_values = linear_solve(
        system, policy_reward, assume_a="gen", check_finite=False,
    )
    reward_derivatives = np.einsum(
        "saj,sak->sjk", policy_derivatives, model.rewards,
    )
    transition_value_derivatives = np.einsum(
        "saj,sat,tk->sjk", policy_derivatives, model.transitions, vector_values,
    )
    right_hand_side = reward_derivatives + model.discount * transition_value_derivatives
    states, parameters, outputs = right_hand_side.shape
    vector_derivatives = linear_solve(
        system,
        right_hand_side.reshape(states, parameters * outputs),
        assume_a="gen",
        check_finite=False,
    ).reshape(states, parameters, outputs)
    full_jacobian = vector_derivatives[model.initial_state].T
    affine_jacobian = full_jacobian[:, :-1] - full_jacobian[:, [-1]]
    gram = affine_jacobian.T @ affine_jacobian
    sign, log_determinant = np.linalg.slogdet(gram)
    area_factor = 0.0 if sign <= 0 else float(np.exp(0.5 * log_determinant))

    independent = evaluate_policy(model, policy)
    return SoftChartPoint(
        weight=weights,
        policy=policy,
        vector_return=independent.initial_return,
        affine_jacobian=affine_jacobian,
        area_factor=area_factor,
        bellman_residual=float(solved.bellman_residual),
        policy_evaluation_residual=float(independent.linear_system_residual),
    )



def _initialize_reference_worker(
    model: TabularMOMDP, temperature: float, tolerance: float,
) -> None:
    global _REFERENCE_WORKER_STATE
    _REFERENCE_WORKER_STATE = (model, temperature, tolerance)


def _evaluate_reference_weight(weight: Array) -> SoftChartPoint:
    if _REFERENCE_WORKER_STATE is None:
        raise RuntimeError("PF-area reference worker was not initialized")
    model, temperature, tolerance = _REFERENCE_WORKER_STATE
    return soft_policy_chart_point(
        model, weight, temperature=temperature, tolerance=tolerance,
    )


def build_pf_area_reference(
    model: TabularMOMDP,
    *,
    temperature: float,
    samples_per_scramble: int,
    scrambles: int = 4,
    seed: int = 7,
    tolerance: float = 1e-11,
    workers: int = 1,
) -> PFAreaReference:
    """Build independent Sobol samples and analytic PF-area factors."""
    if scrambles < 1 or workers < 1:
        raise ValueError("scrambles and workers must be positive")
    weights_blocks = [
        _simplex_sobol(
            model.objectives,
            samples_per_scramble,
            seed=seed + 104_729 * scramble,
        )
        for scramble in range(scrambles)
    ]
    all_weights = np.vstack(weights_blocks)
    if workers == 1:
        points = [
            soft_policy_chart_point(
                model, weight, temperature=temperature, tolerance=tolerance,
            )
            for weight in all_weights
        ]
    else:
        chunk_size = max(1, len(all_weights) // (workers * 16))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_reference_worker,
            initargs=(model, temperature, tolerance),
        ) as executor:
            points = list(executor.map(
                _evaluate_reference_weight, all_weights, chunksize=chunk_size,
            ))
    scramble_ids = np.repeat(np.arange(scrambles), samples_per_scramble)
    return PFAreaReference(
        weights=all_weights,
        vector_returns=np.asarray([point.vector_return for point in points]),
        area_factors=np.asarray([point.area_factor for point in points]),
        scramble_ids=scramble_ids,
        bellman_residuals=np.asarray([point.bellman_residual for point in points]),
        policy_evaluation_residuals=np.asarray([
            point.policy_evaluation_residual for point in points
        ]),
        samples_per_scramble=samples_per_scramble,
        scrambles=scrambles,
        seed=seed,
    )


def evaluate_pf_area_metrics(
    candidate_returns: Array,
    reference: PFAreaReference,
    *, model: TabularMOMDP | None = None,
    compute_hypervolume: bool = True,
) -> tuple[dict, Array]:
    """Compute robust PF-area point-set metrics, IGD, and hypervolume.

    The maximum Voronoi-cell residual is retained for backward-compatible raw
    diagnostics. Paper-facing high-dimensional reports should prefer the
    mean-absolute (R1) and root-mean-square (R2/CV) mass residuals.
    """
    candidates = np.asarray(candidate_returns, dtype=float)
    if candidates.ndim != 2 or candidates.shape[1] != reference.vector_returns.shape[1]:
        raise ValueError("candidate returns do not match the reference dimension")
    if not np.all(np.isfinite(candidates)):
        raise ValueError("candidate returns must be finite")
    lower = reference.vector_returns.min(axis=0)
    span = np.maximum(reference.vector_returns.max(axis=0) - lower, 1e-12)
    normalized_reference = (reference.vector_returns - lower) / span
    normalized_candidates = (candidates - lower) / span
    distances = np.linalg.norm(
        normalized_reference[:, None, :] - normalized_candidates[None, :, :],
        axis=2,
    )
    assignments = np.argmin(distances, axis=1)
    nearest = distances[np.arange(len(distances)), assignments]

    masses = []
    residuals = []
    l1_residuals = []
    l2_residuals = []
    fill_distances = []
    distance_p95s = []
    igds = []
    for scramble in range(reference.scrambles):
        selected = reference.scramble_ids == scramble
        density = reference.area_factors[selected]
        if not np.all(np.isfinite(density)) or density.sum() <= 0.0:
            raise RuntimeError(f"invalid PF-area density in scramble {scramble}")
        probability = density / density.sum()
        mass = np.bincount(
            assignments[selected], weights=probability, minlength=len(candidates),
        )
        masses.append(mass)
        relative = len(candidates) * mass - 1.0
        residuals.append(float(np.max(np.abs(relative))))
        l1_residuals.append(float(np.mean(np.abs(relative))))
        l2_residuals.append(float(np.sqrt(np.mean(relative * relative))))
        fill_distances.append(float(np.max(nearest[selected])))
        distance_p95s.append(float(np.quantile(nearest[selected], 0.95)))
        igds.append(float(np.dot(probability, nearest[selected])))
    masses_array = np.asarray(masses)
    pooled_mass = masses_array.mean(axis=0)
    pooled_relative = len(candidates) * pooled_mass - 1.0
    pooled_residual = float(np.max(np.abs(pooled_relative)))
    pooled_l1 = float(np.mean(np.abs(pooled_relative)))
    pooled_l2 = float(np.sqrt(np.mean(pooled_relative * pooled_relative)))
    pooled_igd = float(np.mean(igds))
    ddof = 1 if reference.scrambles > 1 else 0
    metrics = {
        "uniformity_normalized_return": uniformity(normalized_candidates) if len(normalized_candidates) >= 2 else None,
        "smooth_uniformity_eta20_normalized_return": smooth_uniformity(normalized_candidates, 20.0) if len(normalized_candidates) >= 2 else None,
        "pf_area_voronoi_residual": pooled_residual,
        "pf_area_voronoi_residual_by_scramble": residuals,
        "pf_area_voronoi_residual_standard_error": float(
            np.std(residuals, ddof=ddof) / math.sqrt(reference.scrambles)
        ),
        "pf_area_voronoi_max_reporting_status": "raw_diagnostic_not_high_dimensional_headline",
        "pf_area_mass_l1_residual": pooled_l1,
        "pf_area_mass_l1_residual_by_scramble": l1_residuals,
        "pf_area_mass_l1_residual_standard_error": float(
            np.std(l1_residuals, ddof=ddof) / math.sqrt(reference.scrambles)
        ),
        "pf_area_mass_rms_residual": pooled_l2,
        "pf_area_mass_cv": pooled_l2,
        "pf_area_mass_rms_residual_by_scramble": l2_residuals,
        "pf_area_mass_rms_residual_standard_error": float(
            np.std(l2_residuals, ddof=ddof) / math.sqrt(reference.scrambles)
        ),
        "pf_area_fill_distance": float(np.max(fill_distances)),
        "pf_area_fill_distance_by_scramble": fill_distances,
        "pf_area_fill_distance_standard_error": float(
            np.std(fill_distances, ddof=ddof) / math.sqrt(reference.scrambles)
        ),
        "pf_area_distance_p95": float(np.mean(distance_p95s)),
        "pf_area_distance_p95_by_scramble": distance_p95s,
        "pf_area_distance_p95_standard_error": float(
            np.std(distance_p95s, ddof=ddof) / math.sqrt(reference.scrambles)
        ),
        "area_weighted_igd": pooled_igd,
        "area_weighted_igd_by_scramble": igds,
        "area_weighted_igd_standard_error": float(
            np.std(igds, ddof=ddof) / math.sqrt(reference.scrambles)
        ),
        "reference_samples": int(len(reference.weights)),
        "reference_scrambles": int(reference.scrambles),
        "reference_samples_per_scramble": int(reference.samples_per_scramble),
        "minimum_area_factor": float(np.min(reference.area_factors)),
        "maximum_area_factor": float(np.max(reference.area_factors)),
        "maximum_reference_bellman_residual": float(np.max(reference.bellman_residuals)),
        "maximum_reference_policy_evaluation_residual": float(
            np.max(reference.policy_evaluation_residuals)
        ),
    }
    if compute_hypervolume:
        # Legacy soft-chart-box HV; invalid as a cross-method comparison when
        # an end-to-end population policy leaves the KL-soft policy chart.
        metrics["hypervolume_normalized_regularized_policy_returns"] = float(
            HV(ref_point=np.full(candidates.shape[1], 1.1))(
                1.0 - normalized_candidates
            )
        )
    else:
        metrics["hypervolume_status"] = (
            "not_computed_exact_6d_hv_is_combinatorial_and_not_the_resolution_question"
        )
    if model is not None and compute_hypervolume:
        metrics.update(environment_normalized_hypervolume(candidates, model))
    return metrics, masses_array
