"""Reference and metric contracts independent of a design method."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

Array = np.ndarray


@runtime_checkable
class ReferenceSet(Protocol):
    name: str

    def points(self) -> Array:
        """Return independently generated objective-space reference points."""


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    reference_name: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.reference_name:
            raise ValueError("reference_name must be non-empty")
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not np.isfinite(value):
                raise ValueError("metrics must map names to finite values")
