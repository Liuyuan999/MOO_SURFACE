"""Contracts for exact released population-baseline wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from surface.api.method import MethodResult
from surface.api.problem import ObjectiveProblem
from surface.baselines.external import ExternalDependency


@dataclass(frozen=True)
class PopulationBaselineSpec:
    algorithm: str
    dependency: ExternalDependency
    population_size: int
    evaluation_budget: int
    configuration_identifier: str

    def __post_init__(self) -> None:
        if self.algorithm not in {"moead", "nsga3", "smsemoa", "moead_awa"}:
            raise ValueError("algorithm must be one declared population baseline")
        if self.population_size < 1 or self.evaluation_budget < 1 or not self.configuration_identifier:
            raise ValueError("population size, evaluation budget, and configuration identifier are required")


@runtime_checkable
class PopulationBaseline(Protocol):
    """Only a pinned released implementation may satisfy this wrapper protocol."""

    specification: PopulationBaselineSpec

    def run(self, problem: ObjectiveProblem) -> MethodResult: ...
