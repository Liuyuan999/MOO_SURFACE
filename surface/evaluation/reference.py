"""Explicitly named independent reference point sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class ArrayReference:
    """Frozen objective-space reference points and their generation provenance."""

    name: str
    values: Array
    provenance: str

    def __post_init__(self) -> None:
        points = np.asarray(self.values, dtype=float)
        if not self.name or not self.provenance or points.ndim != 2 or len(points) == 0:
            raise ValueError("reference needs a name, provenance, and nonempty point array")
        if not np.all(np.isfinite(points)):
            raise ValueError("reference values must be finite")
        object.__setattr__(self, "values", points)

    def points(self) -> Array:
        return self.values.copy()
