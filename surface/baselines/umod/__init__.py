"""UMOD release-admission contract; the algorithm remains blocked until sourced."""

from __future__ import annotations

from dataclasses import dataclass

from surface.baselines.external import ExternalDependency


@dataclass(frozen=True)
class UMODReleaseSpec:
    """Fields that must be frozen before any run is called a UMOD reproduction."""

    dependency: ExternalDependency
    mtche_definition_source: str
    moead_configuration_source: str
    pf_model_configuration_source: str
    closest_pair_step_source: str

    def missing_execution_details(self) -> tuple[str, ...]:
        values = {
            "mTche definition": self.mtche_definition_source,
            "MOEA/D configuration": self.moead_configuration_source,
            "PF-model configuration": self.pf_model_configuration_source,
            "closest-pair update": self.closest_pair_step_source,
        }
        return tuple(name for name, value in values.items() if not value)

    def require_execution_ready(self) -> None:
        self.dependency.require_pinned_installation()
        missing = self.missing_execution_details()
        if missing:
            raise RuntimeError(
                "UMOD is not execution-ready: missing released-source details for " + ", ".join(missing)
            )
