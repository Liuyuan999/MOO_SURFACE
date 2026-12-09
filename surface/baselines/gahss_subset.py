"""Official GAHSS hypervolume subset selection over an explicit candidate pool."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess

import numpy as np

from surface.api.method import MethodResult
from surface.baselines.external import ExternalDependency
from surface.baselines.pymoo_population import PymooPopulationBaseline, PymooPopulationSettings
from surface.baselines.source_lock import ExternalBaselineBlocked, matlab_literal, require_git_revision
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem
from surface.runtime.artifacts import write_text_atomic

GAHSS_REVISION = "f460beca5243c1f955f6ffe98990df51bce9d5a9"
GAHSS_DEPENDENCY = ExternalDependency(
    method="Subset (GAHSS)",
    source_url="https://github.com/HisaoLabSUSTC/GAHSS",
    revision=GAHSS_REVISION,
    configuration_source="UMOD paper footnote 6; explicit SURFACE candidate-pool manifest",
)


@dataclass(frozen=True)
class GAHSSSettings:
    selected_size: int
    reference_multiplier: float
    source_root: str
    execution_directory: str
    candidate: PymooPopulationSettings
    matlab_executable: str = "matlab"
    git_executable: str = "git"

    def __post_init__(self) -> None:
        if self.selected_size < 1 or self.reference_multiplier <= 1.0:
            raise ValueError("selected size must be positive and reference multiplier must exceed one")
        if self.selected_size > self.candidate.population_size:
            raise ValueError("selected subset cannot exceed the candidate population")


def _match_selected(candidate: np.ndarray, selected: np.ndarray) -> np.ndarray:
    indices = []
    for row in np.atleast_2d(selected):
        index = int(np.argmin(np.linalg.norm(candidate - row, axis=1)))
        if not np.allclose(candidate[index], row, rtol=1e-9, atol=1e-10):
            raise RuntimeError("GAHSS returned a vector not present in the candidate pool")
        indices.append(index)
    return np.asarray(indices, dtype=int)


class GAHSSSubsetBaseline:
    def __init__(self, settings: GAHSSSettings, *, n_obj: int) -> None:
        self.settings = settings
        self.candidate_baseline = PymooPopulationBaseline(settings.candidate, n_obj=n_obj)

    def run(self, problem: PymooObjectiveProblem) -> MethodResult:
        revision = require_git_revision(
            self.settings.source_root, GAHSS_REVISION, git=self.settings.git_executable
        )
        output = Path(self.settings.execution_directory).resolve()
        output.mkdir(parents=True, exist_ok=True)
        candidates = self.candidate_baseline.run(problem)
        np.savetxt(output / "candidate_objectives.csv", candidates.objectives, delimiter=",")
        driver = output / "gahss_driver.m"
        source = matlab_literal(self.settings.source_root)
        target = matlab_literal(output)
        write_text_atomic(driver, "\n".join((
            f"addpath('{source}');",
            f"Y=readmatrix('{target}/candidate_objectives.csv');",
            f"[S,T]=GAHSS(Y,{self.settings.selected_size},{self.settings.reference_multiplier:.17g});",
            f"writematrix(S,'{target}/selected_objectives.csv');",
            f"writematrix(T,'{target}/selection_time.csv');",
            "exit;",
            "",
        )))
        command = [self.settings.matlab_executable, "-batch", f"run('{matlab_literal(driver)}')"]
        try:
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as error:
            raise ExternalBaselineBlocked(
                f"MATLAB executable not found: {self.settings.matlab_executable}"
            ) from error
        except subprocess.CalledProcessError as error:
            write_text_atomic(output / "matlab.stdout.log", error.stdout or "")
            write_text_atomic(output / "matlab.stderr.log", error.stderr or "")
            raise RuntimeError(f"GAHSS MATLAB process failed with exit code {error.returncode}") from error
        write_text_atomic(output / "matlab.stdout.log", completed.stdout)
        write_text_atomic(output / "matlab.stderr.log", completed.stderr)
        selected = np.atleast_2d(np.loadtxt(output / "selected_objectives.csv", delimiter=","))
        indices = _match_selected(candidates.objectives, selected)
        return MethodResult(
            weights=np.empty((len(indices), 0)),
            decisions=candidates.decisions[indices],
            objectives=candidates.objectives[indices],
            work=candidates.work,
            metadata={
                "algorithm": "subset_gahss",
                "settings": asdict(self.settings),
                "dependency": GAHSS_DEPENDENCY.as_dict(),
                "verified_revision": revision,
                "candidate_indices": indices.tolist(),
                "candidate_metadata": candidates.metadata,
                "selection_time_seconds": float(np.loadtxt(output / "selection_time.csv")),
                "reporting_status": "official_selector_smoke_not_paper_reproduction",
                "fidelity_note": (
                    "The official GAHSS selector is used unchanged, but the UMOD paper does not "
                    "freeze its candidate-front generator; this manifest makes that choice explicit."
                ),
            },
        )
