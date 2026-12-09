"""Comparable compute-budget accounting for every benchmark method."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class WorkCounters:
    """Counters reported alongside quality metrics.

    A scalarized solve is the primary budget unit.  Other counters are kept
    separate rather than converted using an arbitrary exchange rate.
    """

    scalarized_solves: int = 0
    terminal_solves: int = 0
    objective_evaluations: int = 0
    gradient_steps: int = 0
    environment_steps: int = 0
    auxiliary_evaluations: int = 0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.terminal_solves > self.scalarized_solves:
            raise ValueError("terminal_solves cannot exceed scalarized_solves")

    def __add__(self, other: "WorkCounters") -> "WorkCounters":
        if not isinstance(other, WorkCounters):
            return NotImplemented
        return WorkCounters(**{
            name: getattr(self, name) + getattr(other, name)
            for name in asdict(self)
        })

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


ZERO_WORK = WorkCounters()
