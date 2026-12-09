"""Declared benchmark inventory and implementation-status guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Status = Literal["certified", "candidate", "outside_current_formulation"]
Implementation = Literal["runnable", "blocked_external", "official_dependency_available", "first_party_official_in_development", "paper_based_reimplementation"]


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    family: str
    objectives: tuple[int, ...]
    status: Status
    implementation: Implementation
    source: str
    note: str = ""


BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec("dtlz2", "controlled", (2, 3, 4, 6), "certified", "first_party_official_in_development", "main_tchebysheff.tex", "First-party official SURFACE implementation under development."),
    BenchmarkSpec("radial", "controlled", (2, 3), "certified", "first_party_official_in_development", "main_tchebysheff.tex"),
    BenchmarkSpec("quadratic_ls", "controlled", (2, 3), "certified", "first_party_official_in_development", "main_tchebysheff.tex"),
    BenchmarkSpec("zdt1", "synthetic", (2,), "candidate", "official_dependency_available", "pymoo"),
    BenchmarkSpec("zdt2", "synthetic", (2,), "candidate", "official_dependency_available", "pymoo"),
    BenchmarkSpec("zdt3", "synthetic", (2,), "outside_current_formulation", "official_dependency_available", "pymoo"),
    BenchmarkSpec("zdt4", "synthetic", (2,), "candidate", "official_dependency_available", "pymoo"),
    BenchmarkSpec("zdt6", "synthetic", (2,), "candidate", "official_dependency_available", "pymoo"),
    *(BenchmarkSpec(f"dtlz{i}", "synthetic", (2, 3, 4, 6), "candidate" if i < 5 else "outside_current_formulation", "official_dependency_available", "pymoo") for i in range(1, 8)),
    BenchmarkSpec("re21", "engineering", (2,), "candidate", "official_dependency_available", "reproblems@7876b4e465eac381a256e461d1310b8bb2b92846", "Corrected canonical four-bar truss formulation; all objectives minimized."),
    BenchmarkSpec("re37", "engineering", (3,), "candidate", "official_dependency_available", "reproblems@7876b4e465eac381a256e461d1310b8bb2b92846", "Canonical continuous rocket-injector formulation; all objectives minimized."),
    *(BenchmarkSpec(f"re{i}", "engineering", (), "outside_current_formulation", "blocked_external", "reproblem") for i in (22, 33, 41, 42)),
    BenchmarkSpec("deep_sea_treasure", "mogym", (2,), "candidate", "official_dependency_available", "mo-gymnasium"),
    BenchmarkSpec("resource_gathering", "mogym", (3,), "candidate", "official_dependency_available", "mo-gymnasium"),
    BenchmarkSpec("fruit_tree", "mogym", (6,), "candidate", "official_dependency_available", "mo-gymnasium"),
    BenchmarkSpec("minecart", "continuous_rl", (3,), "candidate", "official_dependency_available", "mo-gymnasium"),
    BenchmarkSpec("water_reservoir", "continuous_rl", (2, 3, 4), "candidate", "official_dependency_available", "mo-gymnasium"),
    BenchmarkSpec("adult", "fairness", (2,), "candidate", "blocked_external", "UCI Adult"),
    BenchmarkSpec("compas", "fairness", (2,), "candidate", "blocked_external", "ProPublica COMPAS"),
)


def benchmark(name: str) -> BenchmarkSpec:
    for spec in BENCHMARKS:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown benchmark: {name}")


def runnable_or_error(name: str) -> BenchmarkSpec:
    spec = benchmark(name)
    if spec.implementation == "blocked_external":
        raise RuntimeError(
            f"{name} is blocked: pin and integrate the official source/environment "
            f"before running it; no substitute implementation is permitted."
        )
    return spec
