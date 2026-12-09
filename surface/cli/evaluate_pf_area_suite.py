"""Evaluate PF-area diagnostics from an existing development suite without rerunning methods."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import yaml

from surface.evaluation.synthetic_pf_area import (
    PFMetricUnavailable,
    native_pf_area_certificate,
    pf_area_voronoi_certificate,
)
from surface.runtime.artifacts import write_json_atomic, write_text_atomic
from surface.transport.bernstein_moser import MoserMapM3
from surface.transport.bernstein_moser_m4 import MoserMapM4
from surface.transport.density import DampedCacheDensityM3, PiecewiseLinearDensityM3
from surface.transport.density_m4 import (
    DampedCacheDensityM4,
    PiecewiseLinearDensityM4,
    _locator_geometry,
)


def _load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _load_terminal_m3_map(path: Path) -> MoserMapM3:
    with np.load(path) as state:
        level = int(state["cache_level"])
        values = np.asarray(state["cache_values"], dtype=float)
        integrals = np.asarray(state["cache_integrals"], dtype=float)
        caches = tuple(
            PiecewiseLinearDensityM3(
                level=level,
                values=values[index],
                unnormalized_integral=float(integrals[index]),
            )
            for index in range(len(values))
        )
        density = DampedCacheDensityM3(caches, float(state["alpha"]))
        return MoserMapM3(
            degree=int(state["degree"]),
            coefficients=np.asarray(state["coefficients"], dtype=float),
            density=density,
            uniform_density=float(state["uniform_density"]),
            flow_steps=int(state["flow_steps"]),
        )


def _load_terminal_m4_map(path: Path) -> MoserMapM4:
    with np.load(path) as state:
        level = int(state["cache_level"])
        values = np.asarray(state["cache_values"], dtype=float)
        integrals = np.asarray(state["cache_integrals"], dtype=float)
        locator = _locator_geometry(level)
        caches = tuple(
            PiecewiseLinearDensityM4(
                level=level,
                values=values[index],
                unnormalized_integral=float(integrals[index]),
                _locator=locator,
            )
            for index in range(len(values))
        )
        density = DampedCacheDensityM4(caches, float(state["alpha"]))
        return MoserMapM4(
            degree=int(state["degree"]),
            coefficients=np.asarray(state["coefficients"], dtype=float),
            density=density,
            uniform_density=float(state["uniform_density"]),
            flow_steps=int(state["flow_steps"]),
            device="cpu",
        )


def _unavailable(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason}


def evaluate_suite(suite: str | Path) -> Path:
    suite = Path(suite).resolve()
    config = yaml.safe_load((suite / "config.resolved.yaml").read_text())
    matrix = _load_json(suite / "matrix_status.json")
    evaluation = config.get("evaluation", {})
    low_native = int(evaluation.get("pf_area_native_resolution_low", 8))
    high_native = int(evaluation.get("pf_area_native_resolution_high", 16))
    low_voronoi = int(evaluation.get("pf_area_voronoi_samples_low", 8192))
    high_voronoi = int(evaluation.get("pf_area_voronoi_samples_high", 32768))
    completed_status = config["cell_status"]

    rows = []
    for source in matrix:
        output = {
            "benchmark": source["benchmark"],
            "objectives": int(source["objectives"]),
            "method": source["method"],
            "seed": int(source["seed"]),
            "run_dir": source["run_dir"],
            "source_status": source["status"],
        }
        if source["status"] != completed_status:
            output["native_pf_area"] = _unavailable(
                "source_not_completed", source["status"],
            )
            output["pf_area_voronoi"] = _unavailable(
                "source_not_completed", source["status"],
            )
            rows.append(output)
            continue

        run_dir = Path(source["run_dir"])
        with np.load(run_dir / "trace.npz") as trace:
            weights = np.asarray(trace["weights"], dtype=float)
            objectives = np.asarray(trace["objectives"], dtype=float)

        try:
            output["pf_area_voronoi"] = pf_area_voronoi_certificate(
                source["benchmark"], objectives,
                low_samples=low_voronoi, high_samples=high_voronoi,
            )
        except PFMetricUnavailable as error:
            output["pf_area_voronoi"] = _unavailable("not_applicable", str(error))

        method = source["method"]
        if method not in {"surface", "uniform"}:
            output["native_pf_area"] = _unavailable(
                "not_a_connected_cell_method",
                "native cell residual is defined only for Uniform and SURFACE",
            )
        else:
            transport_map = None
            if method == "surface" and int(source["objectives"]) in {3, 4}:
                state_path = run_dir / "terminal_transport_state.npz"
                if not state_path.exists():
                    output["native_pf_area"] = _unavailable(
                        "requires_surface_rerun_terminal_map_missing",
                        "the source trace predates terminal continuous-map persistence",
                    )
                    rows.append(output)
                    continue
                transport_map = (
                    _load_terminal_m3_map(state_path)
                    if int(source["objectives"]) == 3
                    else _load_terminal_m4_map(state_path)
                )
            try:
                output["native_pf_area"] = native_pf_area_certificate(
                    source["benchmark"], weights,
                    transport_map=transport_map,
                    low_resolution=low_native, high_resolution=high_native,
                )
            except PFMetricUnavailable as error:
                output["native_pf_area"] = _unavailable("not_applicable", str(error))
        rows.append(output)

    analysis = suite / "analysis"
    analysis.mkdir(exist_ok=True)
    write_json_atomic(analysis / "pf_area_evaluation.json", rows)

    columns = (
        "benchmark", "objectives", "method", "seed", "run_dir", "source_status",
        "native_status", "native_residual", "native_refinement_disagreement",
        "voronoi_status", "voronoi_residual", "voronoi_refinement_difference",
    )
    flattened = []
    for row in rows:
        native = row["native_pf_area"]
        voronoi = row["pf_area_voronoi"]
        flattened.append({
            **{key: row[key] for key in columns[:6]},
            "native_status": native["status"],
            "native_residual": native.get("residual"),
            "native_refinement_disagreement": native.get("mass_refinement_disagreement"),
            "voronoi_status": voronoi["status"],
            "voronoi_residual": voronoi.get("residual"),
            "voronoi_refinement_difference": voronoi.get("residual_refinement_difference"),
        })
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(flattened)
    write_text_atomic(analysis / "pf_area_evaluation.csv", stream.getvalue())

    groups: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["benchmark"], row["objectives"], row["method"])].append(row)
    lines = [
        "# Independent PF-area evaluation", "",
        f"Source suite: `{suite}`", "",
        "Native R_PF uses complete connected cells for Uniform/SURFACE. "
        "PF Voronoi is a common point-set imbalance evaluated against an "
        "independently generated equal-area reference.", "",
        "| task | M | method | native seeds | native mean | native max | "
        "Voronoi seeds | Voronoi mean | Voronoi max |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (benchmark, objectives, method), group in sorted(groups.items()):
        native = [
            float(row["native_pf_area"]["residual"]) for row in group
            if row["native_pf_area"]["status"] == "independently_evaluated"
        ]
        voronoi = [
            float(row["pf_area_voronoi"]["residual"]) for row in group
            if row["pf_area_voronoi"]["status"] == "independently_evaluated"
        ]
        formatted = lambda value: "—" if value is None else f"{value:.6g}"
        lines.append(
            f"| {benchmark} | {objectives} | {method} | {len(native)}/{len(group)} | "
            f"{formatted(mean(native) if native else None)} | "
            f"{formatted(max(native) if native else None)} | "
            f"{len(voronoi)}/{len(group)} | "
            f"{formatted(mean(voronoi) if voronoi else None)} | "
            f"{formatted(max(voronoi) if voronoi else None)} |"
        )
    write_text_atomic(analysis / "PF_AREA_REPORT.md", "\n".join(lines) + "\n")
    return analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    args = parser.parse_args(argv)
    print(evaluate_suite(args.suite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

