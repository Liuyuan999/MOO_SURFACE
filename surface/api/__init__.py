"""Stable public contracts for problems, solvers, methods, and evaluation."""

from .evaluation import EvaluationResult, ReferenceSet
from .method import DesignMethod, MethodResult
from .problem import ObjectiveProblem, ProblemSpec
from .solver import ScalarizedSolver, SolverRequest, SolverResult

__all__ = [
    "DesignMethod", "EvaluationResult", "MethodResult", "ObjectiveProblem",
    "ProblemSpec", "ReferenceSet", "ScalarizedSolver", "SolverRequest", "SolverResult",
]
