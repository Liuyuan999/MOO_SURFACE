"""Pinned Pymoo wrappers for the classical population-MOEA baseline block."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.ref_dirs import get_reference_directions

from surface.api.method import MethodResult
from surface.baselines.external import ExternalDependency
from surface.baselines.population import PopulationBaselineSpec
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem
from surface.runtime.work import WorkCounters

AlgorithmName = Literal["moead", "nsga3", "smsemoa"]
PYMOO_DEPENDENCY = ExternalDependency(
    method="Pymoo classical population baselines",
    source_url="https://github.com/anyoptimization/pymoo",
    revision="PyPI distribution pymoo==0.6.1.1",
    package="pymoo",
    required_version="0.6.1.1",
    configuration_source="UMOD paper Table 5; explicit SURFACE smoke manifest",
)


@dataclass(frozen=True)
class PymooPopulationSettings:
    """All algorithm choices that must not fall through to library defaults."""

    algorithm: AlgorithmName
    population_size: int
    evaluation_budget: int
    seed: int
    reference_partitions: int
    n_neighbors: int = 3
    neighbor_mating_probability: float = 0.3
    crossover_probability: float = 0.5
    crossover_eta: float = 20.0
    crossover_offspring: int = 2
    mutation_probability: float = 0.9
    mutation_eta: float = 20.0

    def __post_init__(self) -> None:
        if self.algorithm not in {"moead", "nsga3", "smsemoa"}:
            raise ValueError("unsupported Pymoo population algorithm")
        for name in (
            "population_size", "evaluation_budget", "reference_partitions",
            "n_neighbors", "crossover_offspring",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.evaluation_budget < self.population_size:
            raise ValueError("evaluation_budget must cover the initial population")
        if self.n_neighbors > self.population_size:
            raise ValueError("n_neighbors cannot exceed population_size")
        for name in (
            "neighbor_mating_probability", "crossover_probability", "mutation_probability",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    @property
    def identifier(self) -> str:
        return (
            f"pymoo-0.6.1.1-{self.algorithm}-pop{self.population_size}"
            f"-eval{self.evaluation_budget}-seed{self.seed}"
        )


class PymooPopulationBaseline:
    """Run one explicitly configured Pymoo algorithm and retain its final population."""

    def __init__(self, settings: PymooPopulationSettings, *, n_obj: int) -> None:
        PYMOO_DEPENDENCY.require_pinned_installation()
        self.settings = settings
        self.reference_directions = np.asarray(
            get_reference_directions(
                "das-dennis", n_obj, n_partitions=settings.reference_partitions,
            ),
            dtype=float,
        )
        if len(self.reference_directions) != settings.population_size:
            raise ValueError(
                "population_size must equal the Das-Dennis direction count; "
                f"got {settings.population_size} and {len(self.reference_directions)}"
            )
        self.specification = PopulationBaselineSpec(
            algorithm=settings.algorithm,
            dependency=PYMOO_DEPENDENCY,
            population_size=settings.population_size,
            evaluation_budget=settings.evaluation_budget,
            configuration_identifier=settings.identifier,
        )

    def _operators(self) -> dict[str, object]:
        settings = self.settings
        return {
            "sampling": FloatRandomSampling(),
            "crossover": SBX(
                prob=settings.crossover_probability,
                eta=settings.crossover_eta,
                n_offsprings=settings.crossover_offspring,
            ),
            "mutation": PM(
                prob=settings.mutation_probability,
                eta=settings.mutation_eta,
            ),
        }

    def _algorithm(self):
        settings = self.settings
        operators = self._operators()
        if settings.algorithm == "moead":
            return MOEAD(
                ref_dirs=self.reference_directions,
                n_neighbors=settings.n_neighbors,
                prob_neighbor_mating=settings.neighbor_mating_probability,
                **operators,
            )
        if settings.algorithm == "nsga3":
            return NSGA3(
                ref_dirs=self.reference_directions,
                pop_size=settings.population_size,
                n_offsprings=settings.crossover_offspring,
                eliminate_duplicates=True,
                **operators,
            )
        return SMSEMOA(
            pop_size=settings.population_size,
            n_offsprings=settings.crossover_offspring,
            eliminate_duplicates=True,
            normalize=True,
            **operators,
        )

    def run(self, problem: PymooObjectiveProblem) -> MethodResult:
        if problem.spec.objectives != self.reference_directions.shape[1]:
            raise ValueError("problem objective dimension differs from reference directions")
        result = minimize(
            problem.raw_problem,
            self._algorithm(),
            termination=("n_eval", self.settings.evaluation_budget),
            seed=self.settings.seed,
            verbose=False,
            save_history=False,
        )
        population = result.algorithm.pop
        decisions = np.asarray(population.get("X"), dtype=float)
        objectives = np.asarray(population.get("F"), dtype=float)
        actual_evaluations = int(result.algorithm.evaluator.n_eval)
        if self.settings.algorithm == "moead":
            weights = self.reference_directions.copy()
            weight_semantics = "MOEA/D subproblem directions in population order"
        else:
            weights = np.empty((len(decisions), 0), dtype=float)
            weight_semantics = "no one-to-one preference assignment"
        return MethodResult(
            weights=weights,
            decisions=decisions,
            objectives=objectives,
            work=WorkCounters(objective_evaluations=actual_evaluations),
            metadata={
                "algorithm": self.settings.algorithm,
                "settings": asdict(self.settings),
                "dependency": PYMOO_DEPENDENCY.as_dict(),
                "requested_evaluation_budget": self.settings.evaluation_budget,
                "actual_objective_evaluations": actual_evaluations,
                "reference_directions": self.reference_directions.tolist(),
                "weight_semantics": weight_semantics,
                "population_retention": "complete final population, not result.opt",
                "reporting_status": "smoke_only_not_reportable",
            },
        )
