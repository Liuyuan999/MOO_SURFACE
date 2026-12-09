"""Pinned official Pymoo benchmark adapter for ZDT and DTLZ formulas."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version

from pymoo.problems import get_problem


OFFICIAL_VERSION = "0.6.1.1"
SUPPORTED = frozenset((
    "zdt1", "zdt2", "zdt3", "zdt4", "zdt6",
    "dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6", "dtlz7",
))


@dataclass(frozen=True)
class PymooProvenance:
    package: str
    package_version: str
    problem_name: str


def make_problem(name: str, **kwargs):
    """Construct one canonical Pymoo problem at its locked version."""
    if name not in SUPPORTED:
        raise KeyError(f"unsupported Pymoo benchmark: {name}")
    installed = version("pymoo")
    if installed != OFFICIAL_VERSION:
        raise RuntimeError(f"Pymoo version {installed} is installed; this adapter requires {OFFICIAL_VERSION}.")
    return get_problem(name, **kwargs)


def provenance(name: str) -> PymooProvenance:
    if name not in SUPPORTED:
        raise KeyError(f"unsupported Pymoo benchmark: {name}")
    return PymooProvenance("pymoo", OFFICIAL_VERSION, name)
