"""Deterministic adapters for three released PlatEMO population baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess
from typing import Literal

import numpy as np

from surface.api.method import MethodResult
from surface.baselines.external import ExternalDependency
from surface.baselines.source_lock import ExternalBaselineBlocked, matlab_literal, require_git_revision
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem
from surface.runtime.artifacts import write_text_atomic
from surface.runtime.work import WorkCounters

Array = np.ndarray
PlatEMOAlgorithm = Literal["deagng", "lmpfe", "moead_awa"]

PLATEMO_REVISION = "d25e65d1ffba58dbf4d7e1b5259786187d12968a"
PLATEMO_DEPENDENCY = ExternalDependency(
    method="DEA-GNG, LMPFE, and MOEA/D-AWA",
    source_url="https://github.com/BIMK/PlatEMO",
    revision=PLATEMO_REVISION,
    configuration_source="released PlatEMO class defaults; official-current integration smoke",
)

_REPROBLEM_CLASSES = {"RE21", "RE22", "RE33", "RE37", "RE41", "RE42"}
_CLASSES = {"deagng": "DEAGNG", "lmpfe": "LMPFE", "moead_awa": "MOEADAWA"}
_PARAMETERS = {
    "deagng": (0.1, 0.314),
    "lmpfe": (0.1, 5.0),
    "moead_awa": (0.05, 0.8, 100.0),
}


@dataclass(frozen=True)
class PlatEMOSettings:
    algorithm: PlatEMOAlgorithm
    population_size: int
    evaluation_budget: int
    seed: int
    source_root: str
    execution_directory: str
    matlab_executable: str = "matlab"
    git_executable: str = "git"

    def __post_init__(self) -> None:
        if self.algorithm not in _CLASSES:
            raise ValueError("unsupported PlatEMO algorithm")
        if min(self.population_size, self.evaluation_budget) < 1:
            raise ValueError("population size and evaluation budget must be positive")
        if self.evaluation_budget < self.population_size or self.seed < 0:
            raise ValueError("invalid evaluation budget or seed")


class PlatEMOPopulationBaseline:
    """Invoke the official MATLAB class and retain its complete final population."""

    def __init__(self, settings: PlatEMOSettings) -> None:
        self.settings = settings

    def _reproblem_bridge(self, problem: PymooObjectiveProblem) -> tuple[str, str] | None:
        name = problem.spec.name.upper()
        if name not in _REPROBLEM_CLASSES:
            return None
        class_name = f"SURFACE_{name}"
        lower = " ".join(f"{value:.17g}" for value in problem.lower_bounds)
        upper = " ".join(f"{value:.17g}" for value in problem.upper_bounds)
        body = "\n".join((
            f"classdef {class_name} < PROBLEM",
            "    methods",
            "        function Setting(obj)",
            f"            obj.M = {problem.spec.objectives};",
            f"            obj.D = {problem.n_var};",
            f"            obj.lower = [{lower}];",
            f"            obj.upper = [{upper}];",
            "            obj.encoding = ones(1,obj.D);",
            "        end",
            "        function PopObj = CalObj(~,PopDec)",
            f"            PopObj = zeros(size(PopDec,1),{problem.spec.objectives});",
            "            for index = 1:size(PopDec,1)",
            f"                PopObj(index,:) = {name}(PopDec(index,:));",
            "            end",
            "        end",
            "    end",
            "end",
            "",
        ))
        return class_name, body

    def _driver(self, problem: PymooObjectiveProblem, output: Path) -> str:
        name = problem.spec.name.upper()
        if name not in {"ZDT1", "ZDT2", "ZDT3", "ZDT4", "ZDT6", "DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "DTLZ5", "DTLZ6", "DTLZ7"} | _REPROBLEM_CLASSES:
            raise ValueError(f"unsupported PlatEMO problem class: {name}")
        source = matlab_literal(Path(self.settings.source_root) / "PlatEMO")
        output_literal = matlab_literal(output)
        problem_class = name
        extra_paths: tuple[str, ...] = ()
        constructor = f"Problem={name}('N',{self.settings.population_size},'M',{problem.spec.objectives},'D',{problem.n_var},'maxFE',{self.settings.evaluation_budget});"
        bridge = self._reproblem_bridge(problem)
        if bridge is not None:
            problem_class = bridge[0]
            re_source = matlab_literal(
                problem.raw_problem.reproblem_source_root / "reproblem_matlab_ver"
            )
            extra_paths = (f"addpath('{re_source}');", f"addpath('{output_literal}');")
            constructor = f"Problem={problem_class}('N',{self.settings.population_size},'maxFE',{self.settings.evaluation_budget});"
        parameters = ",".join(f"{value:.17g}" for value in _PARAMETERS[self.settings.algorithm])
        return "\n".join((
            f"addpath(genpath('{source}'));",
            *extra_paths,
            f"rng({self.settings.seed},'twister');",
            constructor,
            f"Algorithm={_CLASSES[self.settings.algorithm]}('parameter',{{{parameters}}},'save',1,'outputFcn',@(A,P)0);",
            f"rng({self.settings.seed},'twister');",
            "Algorithm.Solve(Problem);",
            "Population=Algorithm.result{end,2};",
            f"writematrix(Population.decs,'{output_literal}/decisions.csv');",
            f"writematrix(Population.objs,'{output_literal}/objectives.csv');",
            f"writematrix(Problem.FE,'{output_literal}/work.csv');",
            "exit;",
            "",
        ))

    def run(self, problem: PymooObjectiveProblem) -> MethodResult:
        revision = require_git_revision(
            self.settings.source_root, PLATEMO_REVISION, git=self.settings.git_executable
        )
        output = Path(self.settings.execution_directory).resolve()
        output.mkdir(parents=True, exist_ok=True)
        driver = output / "platemo_driver.m"
        bridge = self._reproblem_bridge(problem)
        if bridge is not None:
            write_text_atomic(output / f"{bridge[0]}.m", bridge[1])
        write_text_atomic(driver, self._driver(problem, output))
        command = [self.settings.matlab_executable, "-batch", f"run('{matlab_literal(driver)}')"]
        try:
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise ExternalBaselineBlocked(
                f"MATLAB executable not found: {self.settings.matlab_executable}"
            ) from error
        except subprocess.CalledProcessError as error:
            write_text_atomic(output / "matlab.stdout.log", error.stdout or "")
            write_text_atomic(output / "matlab.stderr.log", error.stderr or "")
            raise RuntimeError(f"PlatEMO MATLAB process failed with exit code {error.returncode}") from error
        write_text_atomic(output / "matlab.stdout.log", completed.stdout)
        write_text_atomic(output / "matlab.stderr.log", completed.stderr)
        decisions = np.atleast_2d(np.loadtxt(output / "decisions.csv", delimiter=","))
        objectives = np.atleast_2d(np.loadtxt(output / "objectives.csv", delimiter=","))
        actual_evaluations = int(np.loadtxt(output / "work.csv"))
        independent = problem.evaluate(decisions)
        discrepancy = float(np.max(np.abs(independent - objectives)))
        if discrepancy > 1e-8:
            raise RuntimeError(f"PlatEMO/Pymoo objective discrepancy is {discrepancy:.3e}")
        return MethodResult(
            weights=np.empty((len(decisions), 0)),
            decisions=decisions,
            objectives=objectives,
            work=WorkCounters(objective_evaluations=actual_evaluations),
            metadata={
                "algorithm": self.settings.algorithm,
                "settings": asdict(self.settings),
                "dependency": PLATEMO_DEPENDENCY.as_dict(),
                "verified_revision": revision,
                "problem_formulation_source": problem.spec.formulation_source,
                "explicit_algorithm_parameters": _PARAMETERS[self.settings.algorithm],
                "actual_objective_evaluations": actual_evaluations,
                "independent_objective_max_abs_error": discrepancy,
                "population_retention": "complete Algorithm.result{end,2}",
                "reporting_status": "official_current_smoke_not_paper_reproduction",
                "fidelity_note": "A paper-era PlatEMO revision has not yet been identified.",
            },
        )
