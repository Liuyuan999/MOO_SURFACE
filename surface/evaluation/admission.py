"""Admission decisions that preserve, rather than infer, theorem status."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class AdmissionDecision:
    declared_status: str
    admitted: bool
    required_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]

    @property
    def report_status(self) -> str:
        return self.declared_status if self.admitted else f"{self.declared_status}: diagnostics_failed"


def assess_admission(declared_status: str, checks: Mapping[str, bool], *, required: tuple[str, ...]) -> AdmissionDecision:
    """Apply an explicit required-check list without changing theorem labels."""
    if not declared_status:
        raise ValueError("declared_status must be non-empty")
    missing = [name for name in required if name not in checks]
    if missing:
        raise ValueError(f"required diagnostics absent: {', '.join(missing)}")
    failed = tuple(name for name in required if not bool(checks[name]))
    return AdmissionDecision(declared_status, not failed, tuple(required), failed)
