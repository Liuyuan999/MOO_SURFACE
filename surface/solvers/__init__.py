"""Analytic, quadratic, finite-MDP, and pinned external solver interfaces."""

from .fairness_torch import TorchFairnessSettings, TorchFairnessSolver
from .analytic import AnalyticChartSolver
from .linear import WeightedQuadraticSolver
from .mdp import KLSoftValueIteration, SoftValueIterationResult
from .tchebysheff import FullRayTchebysheffSolver, FullRayTchebysheffSpec

__all__ = [
    "AnalyticChartSolver", "FullRayTchebysheffSolver", "FullRayTchebysheffSpec",
    "TorchFairnessSettings", "TorchFairnessSolver",
    "KLSoftValueIteration", "SoftValueIterationResult", "WeightedQuadraticSolver",
]
