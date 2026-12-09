"""Pinned PlatEMO MOEA/D-AWA bridge for finite-MDP policy-logit search."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import savemat

from surface.api.method import MethodResult
from surface.baselines.platemo_population import (
    PLATEMO_DEPENDENCY, PLATEMO_REVISION,
)
from surface.baselines.source_lock import (
    ExternalBaselineBlocked, matlab_literal, require_git_revision,
)
from surface.benchmarks.mogym.policy_logits import MOGymPolicyLogitProblem
from surface.runtime.artifacts import write_text_atomic
from surface.runtime.work import WorkCounters


@dataclass(frozen=True)
class MOGymPlatEMOSettings:
    population_size: int
    evaluation_budget: int
    seed: int
    source_root: str
    execution_directory: str
    matlab_executable: str = "matlab"
    git_executable: str = "git"

    def __post_init__(self) -> None:
        if (
            self.population_size < 1
            or self.evaluation_budget < self.population_size
            or self.seed < 0
        ):
            raise ValueError("invalid MOEA/D-AWA settings")


class MOGymPlatEMOBaseline:
    def __init__(self, settings: MOGymPlatEMOSettings) -> None:
        self.settings = settings

    def _problem_class(self, problem: MOGymPolicyLogitProblem, model_file: Path) -> str:
        raw = problem.raw_problem
        model = raw.model
        return "\n".join((
            "classdef SURFACE_MOGYM_POLICY < PROBLEM",
            "    properties",
            "        transitions; rewards; gamma; initialState; activeStates; actionCount;",
            "    end",
            "    methods",
            "        function Setting(obj)",
            f"            data = load('{matlab_literal(model_file)}');",
            "            obj.transitions = data.transitions;",
            "            obj.rewards = data.rewards;",
            "            obj.gamma = double(data.gamma);",
            "            obj.initialState = double(data.initial_state);",
            "            obj.activeStates = double(data.active_states);",
            "            obj.actionCount = double(data.action_count);",
            f"            obj.M = {model.objectives};",
            f"            obj.D = {problem.n_var};",
            f"            obj.lower = -6*ones(1,{problem.n_var});",
            f"            obj.upper = 6*ones(1,{problem.n_var});",
            f"            obj.encoding = ones(1,{problem.n_var});",
            "        end",
            "        function PopObj = CalObj(obj,PopDec)",
            "            count = size(PopDec,1);",
            "            states = size(obj.transitions,1);",
            "            PopObj = zeros(count,obj.M);",
            "            for individual = 1:count",
            "                logits = reshape(PopDec(individual,:),obj.actionCount,[])';",
            "                logits = logits - max(logits,[],2);",
            "                activePolicy = exp(logits);",
            "                activePolicy = activePolicy ./ sum(activePolicy,2);",
            "                policy = ones(states,obj.actionCount)/obj.actionCount;",
            "                policy(obj.activeStates,:) = activePolicy;",
            "                transition = zeros(states,states);",
            "                reward = zeros(states,obj.M);",
            "                for state = 1:states",
            "                    for action = 1:obj.actionCount",
            "                        transition(state,:) = transition(state,:) + policy(state,action)*reshape(obj.transitions(state,action,:),1,states);",
            "                        reward(state,:) = reward(state,:) + policy(state,action)*reshape(obj.rewards(state,action,:),1,obj.M);",
            "                    end",
            "                end",
            "                values = (eye(states)-obj.gamma*transition)\\reward;",
            "                PopObj(individual,:) = -values(obj.initialState,:);",
            "            end",
            "        end",
            "    end",
            "end",
            "",
        ))

    def _driver(self, problem: MOGymPolicyLogitProblem, output: Path) -> str:
        source = matlab_literal(Path(self.settings.source_root) / "PlatEMO")
        output_literal = matlab_literal(output)
        return "\n".join((
            f"addpath(genpath('{source}'));",
            f"addpath('{output_literal}');",
            f"rng({self.settings.seed},'twister');",
            (
                "Problem=SURFACE_MOGYM_POLICY("
                f"'N',{self.settings.population_size},"
                f"'maxFE',{self.settings.evaluation_budget});"
            ),
            "Algorithm=MOEADAWA('parameter',{0.05,0.8,100},'save',1,'outputFcn',@(A,P)0);",
            f"rng({self.settings.seed},'twister');",
            "Algorithm.Solve(Problem);",
            "Population=Algorithm.result{end,2};",
            f"writematrix(Population.decs,'{output_literal}/decisions.csv');",
            f"writematrix(Population.objs,'{output_literal}/objectives.csv');",
            f"writematrix(Problem.FE,'{output_literal}/work.csv');",
            "exit;",
            "",
        ))

    def run(self, problem: MOGymPolicyLogitProblem) -> MethodResult:
        revision = require_git_revision(
            self.settings.source_root,
            PLATEMO_REVISION,
            git=self.settings.git_executable,
        )
        output = Path(self.settings.execution_directory).resolve()
        output.mkdir(parents=True, exist_ok=True)
        raw = problem.raw_problem
        model = raw.model
        model_file = output / "model.mat"
        savemat(model_file, {
            "transitions": model.transitions,
            "rewards": model.rewards,
            "gamma": np.asarray(model.discount),
            "initial_state": np.asarray(model.initial_state + 1),
            "active_states": raw.active_states + 1,
            "action_count": np.asarray(raw.actions),
        })
        write_text_atomic(
            output / "SURFACE_MOGYM_POLICY.m",
            self._problem_class(problem, model_file),
        )
        driver = output / "platemo_driver.m"
        write_text_atomic(driver, self._driver(problem, output))
        command = [
            self.settings.matlab_executable,
            "-batch",
            f"run('{matlab_literal(driver)}')",
        ]
        try:
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True,
            )
        except FileNotFoundError as error:
            raise ExternalBaselineBlocked(
                f"MATLAB executable not found: {self.settings.matlab_executable}"
            ) from error
        except subprocess.CalledProcessError as error:
            write_text_atomic(output / "matlab.stdout.log", error.stdout or "")
            write_text_atomic(output / "matlab.stderr.log", error.stderr or "")
            raise RuntimeError(
                f"PlatEMO MATLAB process failed with exit code {error.returncode}"
            ) from error
        write_text_atomic(output / "matlab.stdout.log", completed.stdout)
        write_text_atomic(output / "matlab.stderr.log", completed.stderr)
        decisions = np.atleast_2d(np.loadtxt(output / "decisions.csv", delimiter=","))
        objectives = np.atleast_2d(np.loadtxt(output / "objectives.csv", delimiter=","))
        actual = int(np.loadtxt(output / "work.csv"))
        discrepancy = float(np.max(np.abs(problem.evaluate(decisions) - objectives)))
        if discrepancy > 1e-8:
            raise RuntimeError(
                f"PlatEMO/Python policy objective discrepancy is {discrepancy:.3e}"
            )
        return MethodResult(
            weights=np.empty((len(decisions), 0)),
            decisions=decisions,
            objectives=objectives,
            work=WorkCounters(objective_evaluations=actual),
            metadata={
                "algorithm": "moead_awa",
                "settings": asdict(self.settings),
                "dependency": PLATEMO_DEPENDENCY.as_dict(),
                "verified_revision": revision,
                "explicit_algorithm_parameters": [0.05, 0.8, 100.0],
                "actual_objective_evaluations": actual,
                "independent_objective_max_abs_error": discrepancy,
                "population_retention": "complete final subproblem population",
                "policy_problem": "stationary logits with exact discounted evaluation",
                "reporting_status": "source_locked_end_to_end_preliminary",
            },
        )
