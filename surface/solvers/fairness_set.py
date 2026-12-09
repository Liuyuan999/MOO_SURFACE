"""Source-derived set-method adapters for two-objective fairness training.

The training loop follows LibMOON's ``GradBaseMTLSolver``: one classifier and
Adam optimizer per returned point, with objective-gradient coefficients recomputed
on every minibatch.  The small LPs are solved with SciPy because the project
environment does not provide LibMOON's optional CVXOPT/GLPK dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog

from surface.api.solver import SolverResult
from surface.runtime.work import WorkCounters
from surface.solvers.fairness_torch import (
    TorchFairnessSettings, _FairnessMLP, _objective_vector,
)


SET_METHODS = {"epo", "pmgda", "hvgrad", "umod"}


def libmoon_fairness_preferences(settings: TorchFairnessSettings, count: int) -> np.ndarray:
    """Reproduce ``libmoon.util.mtl.get_mtl_prefs`` from frozen constants."""
    ideal = np.asarray(settings.reference_point, dtype=float)
    nadir = ideal + np.asarray(settings.objective_scale, dtype=float)
    first = np.array([nadir[0], ideal[1]])
    second = np.array([ideal[0], nadir[1]])
    angles = np.linspace(np.arctan2(first[1], first[0]), np.arctan2(second[1], second[0]), count)
    preferences = np.column_stack((np.cos(angles), np.sin(angles)))
    return preferences / preferences.sum(axis=1, keepdims=True)


def _flat_objective_gradients(torch, objectives, model: _FairnessMLP):
    rows = []
    parameters = tuple(model.module.parameters())
    for objective in objectives:
        gradients = torch.autograd.grad(objective, parameters, retain_graph=True)
        rows.append(torch.cat([gradient.reshape(-1) for gradient in gradients]))
    return torch.stack(rows)


def _solve_lp(c: np.ndarray, a_ge: np.ndarray, b_ge: np.ndarray) -> np.ndarray | None:
    finite = np.isfinite(b_ge)
    result = linprog(
        -np.asarray(c, dtype=float),
        A_ub=-np.asarray(a_ge, dtype=float)[finite],
        b_ub=-np.asarray(b_ge, dtype=float)[finite],
        A_eq=np.ones((1, len(c))), b_eq=np.ones(1),
        bounds=[(0.0, None)] * len(c), method="highs",
    )
    return np.asarray(result.x, dtype=float) if result.success else None


def _epo_alpha(jacobian, losses, preference) -> np.ndarray:
    values = losses.detach().cpu().numpy().astype(float)
    gradients = jacobian.detach().cpu().numpy().astype(float)
    inverse = 1.0 / np.asarray(preference, dtype=float)
    weighted = inverse * values
    normalized = weighted / max(weighted.sum(), np.finfo(float).eps)
    positive = normalized[normalized > np.finfo(float).eps]
    imbalance = float(np.sum(positive * np.log(positive * len(values))))
    adjustment = inverse * (np.log(np.clip(normalized * len(values), 1.0e-3, np.inf)) - imbalance)
    gram = gradients @ gradients.T
    ca = gram @ adjustment
    if imbalance > 1.0e-4:
        rhs = ca.copy()
        rhs[ca > 0.0] = -np.inf
        rhs[weighted == weighted.max()] = 0.0
        alpha = _solve_lp(ca, gram, rhs)
    else:
        # LibMOON's dominance LP.
        alpha = _solve_lp(gram.sum(axis=1), np.vstack((gram, ca)), np.r_[np.zeros(len(values)), np.max(ca)])
    if alpha is None or not np.all(np.isfinite(alpha)):
        alpha = np.asarray(preference, dtype=float)
    return alpha / alpha.sum()


def _minimum_norm_two(jacobian) -> np.ndarray:
    first, second = (row.detach().cpu().numpy().astype(float) for row in jacobian)
    difference = first - second
    denominator = float(difference @ difference)
    coefficient = 0.5 if denominator <= 1.0e-20 else float(np.clip((second @ (second - first)) / denominator, 0.0, 1.0))
    return np.array([coefficient, 1.0 - coefficient])


def _pmgda_alpha(torch, jacobian, losses, preference, h_eps: float, sigma: float) -> np.ndarray:
    pref = torch.as_tensor(preference, dtype=losses.dtype, device=losses.device)
    unit = pref / torch.clamp(torch.linalg.vector_norm(pref), min=1.0e-12)
    along = torch.sum(losses * unit)
    constraint = torch.linalg.vector_norm(losses - along * unit)
    derivative = torch.autograd.grad(constraint, losses, retain_graph=True)[0]
    if float(constraint.detach().cpu()) < h_eps:
        return _minimum_norm_two(jacobian)
    grad_h = derivative.detach() @ jacobian.detach()
    stacked = torch.cat((jacobian.detach(), grad_h.unsqueeze(0)), dim=0)
    norms = torch.linalg.vector_norm(stacked, dim=1).clamp_min(1.0e-4)
    normalized = stacked / norms[:, None]
    cross = (stacked @ normalized.T).cpu().numpy()
    m = jacobian.shape[0]
    # Variables are the m+1 simplex coefficients and the correction slack.
    a1 = np.c_[-cross, np.r_[-np.ones(m), 0.0]]
    b1 = np.r_[np.zeros(m), -sigma * float(torch.linalg.vector_norm(grad_h).cpu())]
    a2 = np.c_[-np.eye(m + 1), np.zeros(m + 1)]
    a_eq = np.r_[np.ones(m + 1), 0.0][None, :]
    objective = np.r_[np.zeros(m + 1), 1.0]
    result = linprog(
        objective, A_ub=np.vstack((a1, a2)), b_ub=np.r_[b1, np.zeros(m + 1)],
        A_eq=a_eq, b_eq=np.ones(1), bounds=[(None, None)] * (m + 2), method="highs",
    )
    if not result.success:
        return _minimum_norm_two(jacobian)
    mu = result.x[:-1]
    derivative_np = derivative.detach().cpu().numpy()
    norms_np = norms.cpu().numpy()
    alpha = np.array([mu[index] / norms_np[index] + mu[m] * derivative_np[index] / norms_np[m] for index in range(m)])
    if not np.all(np.isfinite(alpha)) or np.allclose(alpha, 0.0):
        return _minimum_norm_two(jacobian)
    return alpha


def _fronts(points: np.ndarray) -> list[np.ndarray]:
    remaining = np.arange(len(points))
    fronts = []
    while len(remaining):
        subset = points[remaining]
        dominated = np.zeros(len(subset), dtype=bool)
        for index, point in enumerate(subset):
            dominated[index] = np.any(np.all(subset <= point, axis=1) & np.any(subset < point, axis=1))
        front = remaining[~dominated]
        fronts.append(front)
        remaining = remaining[dominated]
    return fronts


def _hvgrad_alpha(losses: np.ndarray, reference: np.ndarray) -> np.ndarray:
    dynamic_reference = np.maximum(reference, 1.1 * np.max(losses, axis=0))
    coefficients = np.zeros_like(losses)
    for front in _fronts(losses):
        order = front[np.argsort(losses[front, 0], kind="stable")]
        previous_y = dynamic_reference[1]
        for position, index in enumerate(order):
            next_x = losses[order[position + 1], 0] if position + 1 < len(order) else dynamic_reference[0]
            coefficients[index] = (max(previous_y - losses[index, 1], 0.0), max(next_x - losses[index, 0], 0.0))
            previous_y = losses[index, 1]
    norms = np.linalg.norm(coefficients, axis=1, keepdims=True)
    return coefficients / np.where(norms > 0.0, norms, 1.0)


class _PFModel:
    def __init__(self, torch, device: str) -> None:
        self.module = torch.nn.Sequential(
            torch.nn.Linear(1, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 2),
        ).to(device)


def _update_umod_preferences(torch, preferences, objectives, model, optimizer, train_steps: int, adjust_steps: int):
    angles = torch.atan2(preferences[:, 1], preferences[:, 0]).unsqueeze(1)
    targets = objectives.detach()
    for _ in range(train_steps):
        loss = torch.nn.functional.mse_loss(model.module(angles), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    angle_variable = angles.detach().clone().requires_grad_(True)
    angle_optimizer = torch.optim.Adam([angle_variable], lr=1.0e-3)
    for _ in range(adjust_steps):
        predicted = model.module(angle_variable)
        distances = torch.cdist(predicted, predicted)
        distances = distances + torch.eye(len(predicted), device=predicted.device) * 1.0e6
        minimum = torch.min(distances)
        angle_optimizer.zero_grad(set_to_none=True)
        (-minimum).backward()
        angle_optimizer.step()
        angle_variable.data.clamp_(0.0, np.pi / 2.0)
    updated = torch.cat((torch.cos(angle_variable), torch.sin(angle_variable)), dim=1)
    # Match the pinned fairness runner's post-update endpoint protection.
    return torch.clamp(updated, 1.0e-2, 1.0 - 1.0e-2).detach()


@dataclass(frozen=True)
class FairnessSetMethodSettings:
    method: str
    returned_count: int
    hypervolume_reference_point: tuple[float, float]
    pmgda_h_eps: float = 0.01
    pmgda_sigma: float = 0.95
    umod_update_interval: int = 2000
    umod_pfl_steps: int = 2000
    umod_preference_steps: int = 2000

    def __post_init__(self) -> None:
        if self.method not in SET_METHODS or self.returned_count < 2:
            raise ValueError("invalid fairness set-method settings")


def run_fairness_set_method(settings: TorchFairnessSettings, method: FairnessSetMethodSettings) -> SolverResult:
    import torch

    if settings.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA fairness training requested but unavailable")
    count = method.returned_count
    preferences_np = libmoon_fairness_preferences(settings, count)
    preferences = torch.as_tensor(preferences_np, dtype=torch.float32, device=settings.device)
    models = []
    optimizers = []
    for index in range(count):
        torch.manual_seed(settings.seed + index)
        model = _FairnessMLP(settings.data.input_dimension, settings.hidden_sizes, settings.device)
        models.append(model)
        optimizers.append(torch.optim.Adam(model.module.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay))
    arrays = settings.data.train_features, settings.data.train_labels, settings.data.train_protected
    x = torch.as_tensor(arrays[0], dtype=torch.float32, device=settings.device)
    y = torch.as_tensor(arrays[1], dtype=torch.float32, device=settings.device)
    s = torch.as_tensor(arrays[2], dtype=torch.int64, device=settings.device)
    rng = np.random.default_rng(settings.seed + 100003)
    gradient_steps = 0
    learning_curve = []
    umod_model = _PFModel(torch, settings.device) if method.method == "umod" else None
    umod_optimizer = torch.optim.Adam(umod_model.module.parameters(), lr=1.0e-3) if umod_model else None
    update_events = []
    latest_objectives = None
    for epoch in range(settings.epochs):
        batch_values = []
        for start in range(0, len(x), settings.batch_size):
            permutation = rng.permutation(len(x)) if start == 0 else permutation
            indices = torch.as_tensor(permutation[start:start + settings.batch_size], dtype=torch.int64, device=settings.device)
            objective_rows, jacobians = [], []
            for model in models:
                objectives = _objective_vector(torch, model(x[indices]), y[indices], s[indices], settings)
                objectives.requires_grad_(True)
                objective_rows.append(objectives)
                if method.method in {"epo", "pmgda"}:
                    jacobians.append(_flat_objective_gradients(torch, objectives, model))
            objective_matrix = torch.stack(objective_rows)
            detached = objective_matrix.detach()
            if method.method == "epo":
                alpha = np.stack([_epo_alpha(jacobians[index], objective_rows[index], preferences_np[index]) for index in range(count)])
            elif method.method == "pmgda":
                alpha = np.stack([_pmgda_alpha(torch, jacobians[index], objective_rows[index], preferences_np[index], method.pmgda_h_eps, method.pmgda_sigma) for index in range(count)])
            elif method.method == "hvgrad":
                alpha = _hvgrad_alpha(detached.cpu().numpy(), np.asarray(method.hypervolume_reference_point))
            else:
                normalized = (objective_matrix - torch.as_tensor(settings.reference_point, device=settings.device)) / torch.as_tensor(settings.objective_scale, device=settings.device)
                selected = torch.argmax(normalized / torch.clamp(preferences, min=1.0e-6), dim=1)
                alpha = np.zeros((count, 2), dtype=float)
                selected_np = selected.detach().cpu().numpy()
                denominator = np.clip(preferences_np[np.arange(count), selected_np], 1.0e-2, None)
                alpha[np.arange(count), selected_np] = 1.0 / denominator
            alpha_tensor = torch.as_tensor(alpha, dtype=objective_matrix.dtype, device=settings.device)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            torch.sum(alpha_tensor * objective_matrix).backward()
            for optimizer in optimizers:
                optimizer.step()
            gradient_steps += count
            batch_values.append(detached.cpu().numpy())
            latest_objectives = detached
            if method.method == "umod" and gradient_steps % method.umod_update_interval < count:
                preferences = _update_umod_preferences(
                    torch, preferences, latest_objectives, umod_model, umod_optimizer,
                    method.umod_pfl_steps, method.umod_preference_steps,
                )
                preferences_np = preferences.cpu().numpy()
                update_events.append({"gradient_steps": gradient_steps, "preferences": preferences_np.tolist()})
        learning_curve.append({"epoch": epoch + 1, "mean_batch_objectives": np.mean(batch_values, axis=0).tolist()})

    evaluator = __import__("surface.solvers.fairness_torch", fromlist=["TorchFairnessSolver"]).TorchFairnessSolver(settings)
    decisions = np.stack([model.vector() for model in models])
    train_objectives, train_diagnostics = evaluator.evaluate_parameters(decisions, "train")
    slots = [
        {"slot": index, "weight": preferences_np[index].tolist(), "epochs": settings.epochs,
         "gradient_steps": gradient_steps // count, "train_objectives": train_objectives[index].tolist(),
         "train_accuracy": train_diagnostics[index]["accuracy"], "train_hard_deo": train_diagnostics[index]["hard_deo"],
         "solution_success": bool(np.all(np.isfinite(train_objectives[index])))}
        for index in range(count)
    ]
    return SolverResult(
        decisions=decisions, objectives=train_objectives,
        work=WorkCounters(
            scalarized_solves=count, terminal_solves=count,
            objective_evaluations=gradient_steps + 2 * count,
            gradient_steps=gradient_steps, auxiliary_evaluations=count,
        ),
        diagnostics={
            "solver": f"libmoon_source_derived_{method.method}_fairness_v1",
            "objective_split": "train", "slots": slots,
            "final_preferences": preferences_np.tolist(),
            "learning_curve": learning_curve, "preference_update_events": update_events,
            "lp_backend": "scipy_highs_source_equivalent" if method.method in {"epo", "pmgda"} else None,
        },
    )
