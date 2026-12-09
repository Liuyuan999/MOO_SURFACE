"""Paper-described UMOD-MOEA integration on the pinned Pymoo engine.

The public LibMOON tree is recorded and audited, but its current ``MOEAD_PFL``
file has stale imports and settings that conflict with Table 5.  This adapter
therefore implements the published Algorithm 1/2 explicitly and labels itself
as a reconduction until it is cross-validated against the authors' supplement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import time

import numpy as np
from scipy.spatial.distance import cdist
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.core.callback import Callback
from pymoo.core.decomposition import Decomposition
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions

from surface.api.method import MethodResult
from surface.baselines.external import ExternalDependency
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem
from surface.runtime.work import WorkCounters

LIBMOON_REVISION = "b43d8252ec0deba940786dc7fdbb05d1728b467c"
UMOD_DEPENDENCY = ExternalDependency(
    method="UMOD",
    source_url="https://github.com/xzhang2523/libmoon",
    revision=LIBMOON_REVISION,
    configuration_source="NeurIPS 2024 paper Algorithm 1/2 and Table 5; audited LibMOON source",
)


class ModifiedTchebycheff(Decomposition):
    def __init__(self, weight_epsilon: float) -> None:
        super().__init__()
        self.weight_epsilon = weight_epsilon

    def _do(self, F, weights, **kwargs):
        return (np.abs(F - self.utopian_point) / np.maximum(weights, self.weight_epsilon)).max(axis=1)


@dataclass(frozen=True)
class UMODSettings:
    population_size: int
    evaluation_budget: int
    seed: int
    reference_partitions: int
    update_interval_generations: int
    pfl_training_epochs: int = 1000
    preference_update_steps: int = 1000
    pfl_learning_rate: float = 1e-3
    preference_learning_rate: float = 1e-3
    n_neighbors: int = 3
    neighbor_mating_probability: float = 0.3
    crossover_probability: float = 0.5
    crossover_eta: float = 20.0
    crossover_offspring: int = 2
    mutation_probability: float = 0.9
    mutation_eta: float = 20.0
    torch_device: str = "cpu"
    wall_limit_seconds: float | None = None
    weight_epsilon: float = 1e-4

    def __post_init__(self) -> None:
        integer_fields = (
            "population_size", "evaluation_budget", "reference_partitions",
            "update_interval_generations", "pfl_training_epochs", "preference_update_steps",
            "n_neighbors", "crossover_offspring",
        )
        if any(getattr(self, name) < 1 for name in integer_fields):
            raise ValueError("UMOD integer settings must be positive")
        if self.evaluation_budget < self.population_size or self.seed < 0:
            raise ValueError("invalid UMOD evaluation budget or seed")
        if self.wall_limit_seconds is not None and self.wall_limit_seconds <= 0.0:
            raise ValueError("UMOD wall limit must be positive when configured")
        if self.n_neighbors > self.population_size or self.weight_epsilon <= 0.0:
            raise ValueError("invalid neighborhood or weight epsilon")


def _preferences_to_angles(weights, torch):
    normalized = weights / weights.sum(dim=1, keepdim=True)
    root = torch.sqrt(torch.clamp(normalized, min=0.0))
    angles = []
    for index in range(root.shape[1] - 1):
        tail = torch.linalg.vector_norm(root[:, index + 1 :], dim=1)
        angles.append(torch.atan2(tail, root[:, index]))
    return torch.stack(angles, dim=1)


def _angles_to_preferences(angles, torch):
    count, angle_count = angles.shape
    components = []
    sine_product = torch.ones(count, dtype=angles.dtype, device=angles.device)
    for index in range(angle_count):
        components.append(sine_product * torch.cos(angles[:, index]))
        sine_product = sine_product * torch.sin(angles[:, index])
    components.append(sine_product)
    squared = torch.stack(components, dim=1) ** 2
    return squared / squared.sum(dim=1, keepdim=True)


class _UMODCallback(Callback):
    def __init__(self, settings: UMODSettings, n_obj: int) -> None:
        super().__init__()
        try:
            import torch
            from torch import nn
        except ImportError as error:
            raise RuntimeError("UMOD requires PyTorch; install the project gpu optional dependencies") from error
        self.torch = torch
        self.device = torch.device(settings.torch_device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA UMOD training requested but unavailable")
        torch.manual_seed(settings.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(settings.seed)
        self.settings = settings
        self.model = nn.Sequential(
            nn.Linear(n_obj - 1, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, n_obj),
        ).to(self.device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=settings.pfl_learning_rate)
        self.preference_history: list[list[list[float]]] = []
        self.objective_history: list[list[list[float]]] = []
        self.training_losses: list[float] = []
        self.objective_scales: list[float] = []
        self.minimum_predicted_distances: list[float] = []
        self._history_angles = []
        self._history_objectives = []
        self.started_at = time.perf_counter()
        self.stopped_by_wall_limit = False

    def _wall_expired(self, algorithm) -> bool:
        limit = self.settings.wall_limit_seconds
        if limit is None or time.perf_counter() - self.started_at < limit:
            return False
        algorithm.termination.terminate()
        self.stopped_by_wall_limit = True
        return True

    def _update(self, algorithm) -> None:
        if self._wall_expired(algorithm):
            return
        generation = int(algorithm.n_gen)
        if generation % self.settings.update_interval_generations:
            return
        torch = self.torch
        weights = torch.tensor(
            np.asarray(algorithm.ref_dirs), dtype=torch.float32, device=self.device,
        )
        objectives = torch.tensor(
            np.asarray(algorithm.pop.get("F")), dtype=torch.float32, device=self.device,
        )
        angles = _preferences_to_angles(weights, torch).detach()
        self._history_angles.append(angles)
        self._history_objectives.append(objectives)
        train_x = torch.cat(self._history_angles)
        train_y = torch.cat(self._history_objectives)
        # DTLZ1/DTLZ3 can expose the PFL to transient objective values several
        # orders of magnitude above the ZDT scale. Training the float32 MLP on
        # raw squared errors makes even a short SGD smoke run diverge. A single
        # positive scalar preserves objective-space geometry and closest-pair
        # ordering. Multiplying predictions back before the preference step
        # also preserves the units of the paper-described update.
        objective_scale = torch.clamp(torch.max(torch.abs(train_y)).detach(), min=1.0)
        if not bool(torch.isfinite(objective_scale)):
            raise ValueError("UMOD objective history contains non-finite values")
        normalized_train_y = train_y / objective_scale
        final_loss = float("nan")
        for _ in range(self.settings.pfl_training_epochs):
            if self._wall_expired(algorithm):
                return
            prediction = self.model(train_x)
            loss = torch.mean((prediction - normalized_train_y) ** 2)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            final_loss = float(loss.detach())
        moving = angles.clone()
        minimum = float("nan")
        for _ in range(self.settings.preference_update_steps):
            if self._wall_expired(algorithm):
                return
            moving.requires_grad_(True)
            prediction = self.model(moving) * objective_scale
            distances = torch.cdist(prediction, prediction)
            distances.fill_diagonal_(float("inf"))
            flat = int(torch.argmin(distances).detach())
            first, second = divmod(flat, len(moving))
            minimum = float(distances[first, second].detach())
            distance = torch.linalg.vector_norm(prediction[first] - prediction[second])
            gradient = torch.autograd.grad(distance, moving)[0]
            updated = moving.detach()
            updated[[first, second]] += self.settings.preference_learning_rate * gradient[[first, second]]
            moving = torch.clamp(updated, 0.0, np.pi / 2.0)
        new_weights = _angles_to_preferences(moving, torch).detach().cpu().numpy()
        new_weights = np.maximum(new_weights, self.settings.weight_epsilon)
        new_weights /= new_weights.sum(axis=1, keepdims=True)
        algorithm.ref_dirs = new_weights
        algorithm.neighbors = np.argsort(cdist(new_weights, new_weights), axis=1)[:, : algorithm.n_neighbors]
        self.preference_history.append(new_weights.tolist())
        self.objective_history.append(np.asarray(algorithm.pop.get("F")).tolist())
        self.training_losses.append(final_loss)
        self.objective_scales.append(float(objective_scale.detach().cpu()))
        self.minimum_predicted_distances.append(minimum)

    def metadata(self) -> dict[str, Any]:
        return {
            "preference_history": self.preference_history,
            "objective_history": self.objective_history,
            "pfl_normalized_training_losses": self.training_losses,
            "pfl_objective_scales": self.objective_scales,
            "minimum_predicted_distances": self.minimum_predicted_distances,
            "updates": len(self.preference_history),
            "torch_device": str(self.device),
            "wall_limit_seconds": self.settings.wall_limit_seconds,
            "elapsed_seconds": time.perf_counter() - self.started_at,
            "stopped_by_wall_limit": self.stopped_by_wall_limit,
        }


class UMODPopulationBaseline:
    def __init__(self, settings: UMODSettings, *, n_obj: int) -> None:
        self.settings = settings
        self.reference_directions = np.asarray(
            get_reference_directions("das-dennis", n_obj, n_partitions=settings.reference_partitions),
            dtype=float,
        )
        if len(self.reference_directions) != settings.population_size:
            raise ValueError("population_size must equal the Das-Dennis direction count")

    def run(self, problem: PymooObjectiveProblem) -> MethodResult:
        settings = self.settings
        callback = _UMODCallback(settings, problem.spec.objectives)
        algorithm = MOEAD(
            ref_dirs=np.maximum(self.reference_directions, settings.weight_epsilon),
            n_neighbors=settings.n_neighbors,
            decomposition=ModifiedTchebycheff(settings.weight_epsilon),
            prob_neighbor_mating=settings.neighbor_mating_probability,
            sampling=FloatRandomSampling(),
            crossover=SBX(
                prob=settings.crossover_probability,
                eta=settings.crossover_eta,
                n_offsprings=settings.crossover_offspring,
            ),
            mutation=PM(prob=settings.mutation_probability, eta=settings.mutation_eta),
        )
        algorithm.ref_dirs /= algorithm.ref_dirs.sum(axis=1, keepdims=True)
        result = minimize(
            problem.raw_problem,
            algorithm,
            termination=("n_eval", settings.evaluation_budget),
            seed=settings.seed,
            callback=callback,
            verbose=False,
            save_history=False,
        )
        final_algorithm = result.algorithm
        decisions = np.asarray(final_algorithm.pop.get("X"), dtype=float)
        objectives = np.asarray(final_algorithm.pop.get("F"), dtype=float)
        actual = int(final_algorithm.evaluator.n_eval)
        return MethodResult(
            weights=np.asarray(final_algorithm.ref_dirs, dtype=float),
            decisions=decisions,
            objectives=objectives,
            work=WorkCounters(objective_evaluations=actual),
            metadata={
                "algorithm": "umod",
                "settings": asdict(settings),
                "dependency": UMOD_DEPENDENCY.as_dict(),
                "history": final_algorithm.callback.metadata(),
                "requested_evaluation_budget": settings.evaluation_budget,
                "actual_objective_evaluations": actual,
                "reporting_status": "paper_described_reconduction_smoke_not_reportable",
                "fidelity_note": (
                    "Uses Algorithm 1/2 and Table 5 explicitly. The audited LibMOON MOEAD_PFL "
                    "module has stale imports and conflicts with Table 5 (Adam/500 epochs and a "
                    "two-hidden-layer model), so final reproduction remains gated on supplement validation."
                ),
            },
        )
