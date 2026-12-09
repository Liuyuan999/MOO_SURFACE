"""Pinned external-source provenance and admission guardrails."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any


@dataclass(frozen=True)
class ExternalDependency:
    method: str
    source_url: str
    revision: str
    package: str | None = None
    required_version: str | None = None
    configuration_source: str | None = None

    def __post_init__(self) -> None:
        if not self.method or not self.source_url or not self.revision:
            raise ValueError("method, source_url, and revision must be recorded")
        if (self.package is None) != (self.required_version is None):
            raise ValueError("package and required_version must be supplied together")

    def installed_version(self) -> str | None:
        if self.package is None:
            return None
        try:
            return version(self.package)
        except PackageNotFoundError:
            return None

    def require_pinned_installation(self) -> None:
        if self.package is None:
            return
        installed = self.installed_version()
        if installed != self.required_version:
            raise RuntimeError(
                f"{self.method} requires {self.package}=={self.required_version}; found {installed!r}. "
                "Do not substitute another implementation or defaults."
            )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
