"""Uniform and source-pinned external baseline interfaces."""

from .external import ExternalDependency
from .uniform import UniformResult, fixed_grid, fixed_m3_grid

__all__ = ["ExternalDependency", "UniformResult", "fixed_grid", "fixed_m3_grid"]
