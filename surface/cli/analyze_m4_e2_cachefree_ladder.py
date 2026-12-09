"""Analyze independently scheduled faithful cache-free M=4 E.2 levels."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import warnings

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def analyze(
    source: Path, output: Path, *, tag: str,
    expected_levels: tuple[int, ...] = (2, 3, 4, 5, 6),
) -> Path:
    rows: list[dict] = []
    for suite in sorted((source / "_suites").glob(f"*-{tag}-p*")):
        if not (suite / "matrix_status.json").is_file():
            continue
        matrix = _json(suite / "matrix_status.json")
        for entry in matrix:
            if entry["method"] != "surface":
                continue
            run_dir = Path(entry["run_dir"])
            metrics = _json(run_dir / "metrics.json")
            metadata = _json(run_dir / "method_metadata.json")
            terminal = metadata["transport_certificates"][-1]
            update_times = [item["stage_wall_time_seconds"] for item in metadata.get("update_diagnostics", [])]
            pointset = metrics["pf_area_pointset"]["high"]
            level = int(suite.name.rsplit("-p", 1)[1])
            row = {
                "partition_level": level,
                "returned_points": (level + 1) * (level + 2) * (level + 3) // 6,
                "free_probes": (level + 1) * (level + 2) * (level + 3) // 6 - 4,
                "suite": str(suite.resolve()),
                "run_dir": str(run_dir.resolve()),
                "heldout_divergence_error": float(terminal["heldout_divergence_error"]),
                "curved_mass_residual": float(terminal["independent_mass_residual_high"]),
                "mass_refinement_disagreement": float(terminal["mass_refinement_disagreement"]),
                "maximum_face_drift": float(terminal["maximum_face_drift"]),
                "minimum_orientation_ratio": float(terminal["minimum_orientation_ratio"]),
                "maximum_cell_condition": float(terminal["maximum_cell_condition"]),
                "heldout_s4_equivariance_error": float(terminal["heldout_s4_equivariance_error"]),
                "source_density_normalization_error": float(terminal["source_density_normalization_error"]),
                "component_normalization_disagreement": float(terminal["component_normalization_disagreement"]),
                "flat_mass_residual": float(terminal["flat_mass_residual"]),
                "flat_mass_cv": float(terminal["flat_mass_cv"]),
                "pf_area_voronoi_residual": float(pointset["mass_max_relative_deviation"]),
                "pf_area_igd": float(pointset["area_weighted_igd"]),
                "wall_time_seconds": float(metrics["wall_time_seconds"]),
                "density_representation_wall_time_seconds": float(sum(item.get("density_representation", 0.0) for item in update_times)),
                "transport_fit_wall_time_seconds": float(sum(item.get("transport_fit", 0.0) for item in update_times)),
                "certificate_wall_time_seconds": float(sum(item.get("certificate", 0.0) for item in update_times)),
                "peak_rss_kb": metrics.get("peak_rss_kb"),
            }
            checks = {
                "heldout_divergence": row["heldout_divergence_error"] <= 0.75,
                "curved_mass": row["curved_mass_residual"] <= 0.25,
                "mass_refinement": row["mass_refinement_disagreement"] <= 0.15,
                "face_drift": row["maximum_face_drift"] <= 1.0e-9,
                "orientation": row["minimum_orientation_ratio"] >= 0.01,
                "conditioning": row["maximum_cell_condition"] <= 30.0,
            }
            row["certificate_checks"] = checks
            row["certificate_warnings"] = [
                name for name, satisfied in checks.items() if not satisfied
            ]
            if row["certificate_warnings"]:
                warnings.warn(
                    f"SURFACE p={level} certificate warnings: "
                    f"{', '.join(row['certificate_warnings'])}; output retained",
                    RuntimeWarning,
                )
            rows.append(row)
    rows.sort(key=lambda row: row["partition_level"])
    levels = [row["partition_level"] for row in rows]
    if levels != list(expected_levels):
        raise RuntimeError(
            "faithful ladder incomplete: "
            f"expected levels {list(expected_levels)}, observed {levels}"
        )
    warning_levels = [
        row["partition_level"] for row in rows if row["certificate_warnings"]
    ]
    certificate_status = (
        "completed_with_certificate_warnings"
        if warning_levels else "completed_without_certificate_warnings"
    )
    payload = {
        "schema_version": "m4-e2-cachefree-faithful-ladder-v3-warning-only",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "certificate_status": certificate_status,
        "warning_only": True,
        "levels_with_certificate_warnings": warning_levels,
        "certificate_thresholds": {
            "heldout_divergence_error": 0.75,
            "curved_mass_residual": 0.25,
            "mass_refinement_disagreement": 0.15,
            "maximum_face_drift": 1.0e-9,
            "minimum_orientation_ratio": 0.01,
            "maximum_cell_condition": 30.0,
        },
        "flat_metrics_are_not_transport_gates": True,
        "rows": rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output / "summary.json", payload)
    write_json_atomic(output / "launch_decision.json", {
        "status": "completed",
        "certificate_status": certificate_status,
        "warning_only": True,
        "levels_with_certificate_warnings": warning_levels,
        "analysis": str(output.resolve()),
    })
    fields = list(rows[0])
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(output / "results.csv", stream.getvalue())
    lines = [
        "# Faithful cache-free M=4 E.2 transport ladder", "",
        f"Run status: **completed**. Certificate status: **{certificate_status}**.", "",
        "Certificate thresholds generate warnings only; they do not accept, reject, censor, or replace SURFACE output.", "",
        "| p | free N | div | curved mass | refinement | norm | face drift | orientation | condition | flat max | flat CV | warnings |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        warning_text = ", ".join(row["certificate_warnings"]) or "none"
        lines.append(
            f"| {row['partition_level']} | {row['free_probes']} | {row['heldout_divergence_error']:.6g} | "
            f"{row['curved_mass_residual']:.6g} | {row['mass_refinement_disagreement']:.6g} | "
            f"{row['source_density_normalization_error']:.3g} | {row['maximum_face_drift']:.3g} | "
            f"{row['minimum_orientation_ratio']:.6g} | {row['maximum_cell_condition']:.6g} | "
            f"{row['flat_mass_residual']:.6g} | {row['flat_mass_cv']:.6g} | "
            f"{warning_text} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path,
        default=Path("results/controlled_e2_m4_cachefree"),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tag", default="dtlz2-m4-e2-cachefree-s4-v2")
    parser.add_argument(
        "--expected-levels", type=int, nargs="+", default=[2, 3, 4, 5, 6],
        help="exact ordered partition levels required for a complete ladder",
    )
    parser.add_argument("--decision-output", type=Path)
    args = parser.parse_args(argv)
    output = analyze(
        args.source, args.output, tag=args.tag,
        expected_levels=tuple(args.expected_levels),
    )
    decision = _json(output / "launch_decision.json")
    if args.decision_output is not None:
        write_json_atomic(args.decision_output, decision)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
