"""Transport certificates and explicit admission checks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransportCertificate:
    compatibility_shift: float
    heldout_divergence_error: float
    mass_defect: float
    min_orientation_ratio: float
    max_cell_condition: float
    face_drift: float

    def admissible(self, *, max_heldout_divergence: float, max_face_drift: float,
                   max_mass_defect: float = float("inf"), min_orientation_ratio: float = 0.0) -> bool:
        return (
            abs(self.heldout_divergence_error) <= max_heldout_divergence
            and abs(self.mass_defect) <= max_mass_defect
            and abs(self.face_drift) <= max_face_drift
            and self.min_orientation_ratio > min_orientation_ratio
        )

    def require_admissible(self, *, max_heldout_divergence: float, max_face_drift: float,
                           max_mass_defect: float = float("inf"), min_orientation_ratio: float = 0.0) -> None:
        if not self.admissible(
            max_heldout_divergence=max_heldout_divergence,
            max_face_drift=max_face_drift,
            max_mass_defect=max_mass_defect,
            min_orientation_ratio=min_orientation_ratio,
        ):
            raise RuntimeError(
                "transport certificate failed: "
                f"heldout={self.heldout_divergence_error}, mass_defect={self.mass_defect}, "
                f"orientation={self.min_orientation_ratio}, face_drift={self.face_drift}"
            )
