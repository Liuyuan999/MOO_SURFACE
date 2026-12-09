"""Shared GPU-capable scalarized trainer for frozen fairness protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from surface.api.solver import SolverRequest, SolverResult
from surface.benchmarks.fairness.data import FairnessData
from surface.runtime.work import WorkCounters

Array = np.ndarray


@dataclass(frozen=True)
class TorchFairnessSettings:
    data: FairnessData
    seed: int
    hidden_sizes: tuple[int, ...]
    activation: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    fairness_surrogate: str
    fairness_sensitivity: float
    scalarization: str
    reference_point: tuple[float, float]
    objective_scale: tuple[float, float]
    pbi_penalty: float = 1.0
    device: str = "cuda"

    def __post_init__(self) -> None:
        if any(value < 1 for value in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain only positive widths")
        if self.activation.lower() != "relu":
            raise ValueError("the current paper-compatible fairness model requires ReLU")
        if self.epochs < 1 or self.batch_size < 1 or self.learning_rate <= 0.0:
            raise ValueError("epochs, batch_size, and learning_rate must be positive")
        if self.weight_decay < 0.0 or self.fairness_sensitivity <= 0.0:
            raise ValueError("weight decay and fairness sensitivity are invalid")
        if self.fairness_surrogate not in {
            "libmoon_deo_tanh_sum_v1", "deo_tanh_mean_gap_v1",
        }:
            raise ValueError("unsupported frozen fairness surrogate")
        if self.scalarization not in {
            "linear", "weighted_tchebysheff", "modified_tchebysheff",
            "smooth_tchebysheff", "pbi", "libmoon_ls", "libmoon_mtche",
            "libmoon_pbi",
        }:
            raise ValueError("unsupported fairness scalarization")
        if len(self.reference_point) != 2 or len(self.objective_scale) != 2:
            raise ValueError("fairness reference point and objective scale must have length two")
        if any(not np.isfinite(value) for value in (*self.reference_point, *self.objective_scale)):
            raise ValueError("fairness scalarization constants must be finite")
        if any(value <= 0.0 for value in self.objective_scale):
            raise ValueError("objective_scale values must be positive")
        if not np.isfinite(self.pbi_penalty) or self.pbi_penalty < 0.0:
            raise ValueError("pbi_penalty must be finite and nonnegative")


class _FairnessMLP:
    def __init__(self, input_dimension: int, hidden_sizes: tuple[int, ...], device: str) -> None:
        import torch

        layers: list[Any] = []
        width = input_dimension
        for hidden in hidden_sizes:
            layers.extend((torch.nn.Linear(width, hidden), torch.nn.ReLU()))
            width = hidden
        layers.append(torch.nn.Linear(width, 1))
        self.torch = torch
        self.module = torch.nn.Sequential(*layers).to(device)
        self.device = device

    def __call__(self, features):
        return self.module(features).squeeze(-1)

    def vector(self) -> Array:
        return self.torch.nn.utils.parameters_to_vector(
            self.module.parameters()
        ).detach().cpu().numpy().astype(float)

    def load_vector(self, vector: Array) -> None:
        tensor = self.torch.as_tensor(vector, dtype=self.torch.float32, device=self.device)
        expected = sum(parameter.numel() for parameter in self.module.parameters())
        if tensor.numel() != expected:
            raise ValueError(f"warm-start parameter count {tensor.numel()} != {expected}")
        self.torch.nn.utils.vector_to_parameters(tensor, self.module.parameters())


def _deo_surrogate(torch, logits, labels, protected, kind: str, sensitivity: float):
    probabilities = torch.sigmoid(logits)
    favorable = labels == 1
    privileged = protected == 1
    first = torch.tanh(sensitivity * torch.relu(probabilities[favorable & privileged]))
    second = torch.tanh(sensitivity * torch.relu(probabilities[favorable & ~privileged]))
    if kind == "libmoon_deo_tanh_sum_v1":
        return torch.abs(first.sum() - second.sum()) / logits.shape[0]
    first_mean = first.mean() if first.numel() else logits.sum() * 0.0
    second_mean = second.mean() if second.numel() else logits.sum() * 0.0
    return torch.abs(first_mean - second_mean)


def _objective_vector(torch, logits, labels, protected, settings: TorchFairnessSettings):
    prediction = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    fairness = _deo_surrogate(
        torch, logits, labels, protected,
        settings.fairness_surrogate, settings.fairness_sensitivity,
    )
    return torch.stack((prediction, fairness))


def _scalarize(torch, objectives, weights, settings: TorchFairnessSettings):
    reference = torch.as_tensor(settings.reference_point, dtype=objectives.dtype, device=objectives.device)
    scale = torch.as_tensor(settings.objective_scale, dtype=objectives.dtype, device=objectives.device)
    normalized = (objectives - reference) / scale
    if settings.scalarization == "libmoon_ls":
        return torch.sum(weights * normalized)
    if settings.scalarization == "libmoon_mtche":
        selected = torch.argmax(normalized / torch.clamp(weights, min=1e-6))
        return normalized[selected]
    if settings.scalarization == "libmoon_pbi":
        direction = weights / torch.clamp(torch.linalg.vector_norm(weights), min=1e-12)
        distance_along = torch.sum(normalized * direction)
        projection = distance_along * direction
        distance_orthogonal = torch.linalg.vector_norm(normalized - projection)
        return distance_along + settings.pbi_penalty * distance_orthogonal
    shifted = torch.abs(normalized)
    if settings.scalarization == "linear":
        return torch.sum(weights * shifted)
    if settings.scalarization == "weighted_tchebysheff":
        return torch.max(weights * shifted)
    if settings.scalarization == "modified_tchebysheff":
        return torch.max(shifted / torch.clamp(weights, min=1e-6))
    if settings.scalarization == "pbi":
        direction = weights / torch.clamp(torch.linalg.vector_norm(weights), min=1e-12)
        distance_along = torch.sum(shifted * direction)
        projection = distance_along * direction
        distance_orthogonal = torch.linalg.vector_norm(shifted - projection)
        return distance_along + settings.pbi_penalty * distance_orthogonal
    return torch.logsumexp(20.0 * weights * shifted, dim=0) / 20.0


def _hard_deo(logits: Array, labels: Array, protected: Array) -> float:
    prediction = np.asarray(logits) >= 0.0
    favorable = np.asarray(labels) == 1
    rates = []
    for group in (0, 1):
        selected = favorable & (np.asarray(protected) == group)
        rates.append(float(np.mean(prediction[selected])) if np.any(selected) else np.nan)
    return float(abs(rates[0] - rates[1])) if np.all(np.isfinite(rates)) else float("nan")


class TorchFairnessSolver:
    """Batched trainer with slot-aligned neural-network warm starts."""

    def __init__(self, settings: TorchFairnessSettings) -> None:
        import torch

        self.settings = settings
        if settings.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA fairness training requested but torch.cuda.is_available() is false")
        self.torch = torch
        self._solve_calls = 0

    def _model(self, seed: int) -> _FairnessMLP:
        torch = self.torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return _FairnessMLP(
            self.settings.data.input_dimension,
            self.settings.hidden_sizes,
            self.settings.device,
        )

    def _arrays(self, split: str) -> tuple[Array, Array, Array]:
        data = self.settings.data
        if split == "train":
            return data.train_features, data.train_labels, data.train_protected
        if split == "validation":
            return data.validation_features, data.validation_labels, data.validation_protected
        if split == "test":
            return data.test_features, data.test_labels, data.test_protected
        raise ValueError(f"unknown fairness split {split!r}")

    def _evaluate_model(self, model: _FairnessMLP, split: str) -> tuple[Array, dict[str, float]]:
        torch = self.torch
        features, labels, protected = self._arrays(split)
        if len(features) == 0:
            raise ValueError(f"fairness split {split!r} is empty")
        x = torch.as_tensor(features, dtype=torch.float32, device=self.settings.device)
        y = torch.as_tensor(labels, dtype=torch.float32, device=self.settings.device)
        s = torch.as_tensor(protected, dtype=torch.int64, device=self.settings.device)
        with torch.no_grad():
            logits = model(x)
            objectives = _objective_vector(torch, logits, y, s, self.settings)
        logits_np = logits.detach().cpu().numpy()
        return objectives.detach().cpu().numpy().astype(float), {
            "accuracy": float(np.mean((logits_np >= 0.0) == (labels == 1))),
            "hard_deo": _hard_deo(logits_np, labels, protected),
        }

    def evaluate_parameters(self, decisions: Array, split: str = "test") -> tuple[Array, list[dict[str, float]]]:
        values, diagnostics = [], []
        for index, vector in enumerate(np.asarray(decisions, dtype=float)):
            model = self._model(self.settings.seed + 900000 + index)
            model.load_vector(vector)
            objective, diagnostic = self._evaluate_model(model, split)
            values.append(objective)
            diagnostics.append(diagnostic)
        return np.asarray(values), diagnostics

    def _train_one(self, weight: Array, warm: Array | None, seed: int, epochs: int):
        torch = self.torch
        settings = self.settings
        model = self._model(seed)
        if warm is not None:
            model.load_vector(warm)
        optimizer = torch.optim.Adam(
            model.module.parameters(), lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )
        features, labels, protected = self._arrays("train")
        x = torch.as_tensor(features, dtype=torch.float32, device=settings.device)
        y = torch.as_tensor(labels, dtype=torch.float32, device=settings.device)
        s = torch.as_tensor(protected, dtype=torch.int64, device=settings.device)
        weight_tensor = torch.as_tensor(weight, dtype=torch.float32, device=settings.device)
        rng = np.random.default_rng(seed + 100003)
        gradient_steps = 0
        learning_curve = []
        for epoch in range(epochs):
            permutation = rng.permutation(len(features))
            epoch_values = []
            for start in range(0, len(features), settings.batch_size):
                indices = torch.as_tensor(
                    permutation[start:start + settings.batch_size],
                    dtype=torch.int64, device=settings.device,
                )
                objectives = _objective_vector(
                    torch, model(x[indices]), y[indices], s[indices], settings,
                )
                loss = _scalarize(torch, objectives, weight_tensor, settings)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                gradient_steps += 1
                epoch_values.append(objectives.detach().cpu().numpy())
            learning_curve.append({
                "epoch": epoch + 1,
                "mean_batch_objectives": np.mean(epoch_values, axis=0).tolist(),
            })
        train_objectives, train_diagnostic = self._evaluate_model(model, "train")
        test_objectives, test_diagnostic = self._evaluate_model(model, "test")
        diagnostics = {
            "used_warm_start": warm is not None,
            "epochs": epochs,
            "gradient_steps": gradient_steps,
            "learning_curve": learning_curve,
            "train_objectives": train_objectives.tolist(),
            "test_objectives": test_objectives.tolist(),
            "train_accuracy": train_diagnostic["accuracy"],
            "test_accuracy": test_diagnostic["accuracy"],
            "train_hard_deo": train_diagnostic["hard_deo"],
            "test_hard_deo": test_diagnostic["hard_deo"],
            "solution_success": bool(np.all(np.isfinite(train_objectives))),
        }
        return model.vector(), train_objectives, gradient_steps, diagnostics

    def solve(self, request: SolverRequest) -> SolverResult:
        if request.weights.shape[1] != 2:
            raise ValueError("fairness solver requires two objective weights")
        epochs = self.settings.epochs if request.inner_steps is None else int(request.inner_steps)
        if epochs < 1:
            raise ValueError("fairness solve requires at least one epoch")
        decisions, objectives, slots = [], [], []
        total_gradient_steps = 0
        for index, weight in enumerate(request.weights):
            warm = None if request.warm_starts is None else request.warm_starts[index]
            seed = self.settings.seed + 1009 * self._solve_calls + index
            decision, objective, gradient_steps, diagnostic = self._train_one(
                weight, warm, seed, epochs,
            )
            decisions.append(decision)
            objectives.append(objective)
            slots.append({"slot": index, "weight": weight.tolist(), **diagnostic})
            total_gradient_steps += gradient_steps
        self._solve_calls += 1
        count = len(request.weights)
        return SolverResult(
            decisions=np.asarray(decisions),
            objectives=np.asarray(objectives),
            work=WorkCounters(
                scalarized_solves=count,
                terminal_solves=count if request.terminal else 0,
                objective_evaluations=total_gradient_steps + 2 * count,
                gradient_steps=total_gradient_steps,
                auxiliary_evaluations=count,
            ),
            diagnostics={
                "solver": "torch_fairness_shared_v1",
                "objective_split": "train",
                "slots": slots,
            },
        )
