"""Analysis and decision artifacts for the controlled M=3 transport ablation."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def finest_independent_residual(metrics: Mapping[str, Any]) -> float | None:
    residuals = metrics.get("independent_curved_cell_residuals")
    if not isinstance(residuals, Mapping) or not residuals:
        return None
    parsed: list[tuple[int, float]] = []
    for key, value in residuals.items():
        number = _finite(value)
        try:
            level = int(key)
        except (TypeError, ValueError):
            continue
        if number is not None:
            parsed.append((level, number))
    return max(parsed)[1] if parsed else None


def diagnostic_row(entry: Mapping[str, Any]) -> dict[str, Any]:
    metrics = entry.get("metrics")
    metrics = metrics if isinstance(metrics, Mapping) else {}
    reference_mass = _finite(metrics.get("reference_density_mass"))
    peak_cuda = _finite(entry.get("peak_cuda_memory_bytes"))
    return {
        "status": entry.get("status"),
        "scenario_id": entry.get("scenario_id"),
        "scenario_role": entry.get("scenario_role"),
        "benchmark": entry.get("benchmark"),
        "kappa": entry.get("kappa"),
        "variant_id": entry.get("variant_id"),
        "method": entry.get("method"),
        "run_dir": entry.get("run_dir"),
        "wall_time_seconds": _finite(entry.get("wall_time_seconds")),
        "peak_cuda_memory_bytes": entry.get("peak_cuda_memory_bytes"),
        "peak_cuda_memory_gib": peak_cuda / 2**30 if peak_cuda is not None else None,
        "process_max_rss_kb": entry.get("process_max_rss_kb"),
        "finest_independent_residual": finest_independent_residual(metrics),
        "curved_cell_refinement_disagreement": _finite(
            metrics.get("curved_cell_refinement_disagreement")
        ),
        "minimum_orientation_ratio": _finite(metrics.get("minimum_orientation_ratio")),
        "maximum_face_drift": _finite(metrics.get("maximum_face_drift")),
        "maximum_mass_defect": _finite(metrics.get("maximum_mass_defect")),
        "maximum_cell_condition": _finite(metrics.get("maximum_cell_condition")),
        "heldout_divergence_error": _finite(metrics.get("heldout_divergence_error")),
        "reference_density_mass_error": (
            abs(reference_mass - 1.0) if reference_mass is not None else None
        ),
        "analytic_density_normalization_disagreement": _finite(
            metrics.get("analytic_density_normalization_disagreement")
        ),
    }


def _check(
    checks: list[dict[str, Any]],
    *,
    scenario_id: str,
    method: str,
    metric: str,
    value: float | None,
    threshold: float,
    relation: str,
) -> None:
    if value is None:
        passed = False
    elif relation == "min":
        passed = value >= threshold
    elif relation == "max":
        passed = value <= threshold
    else:
        raise ValueError(f"unsupported threshold relation: {relation}")
    checks.append({
        "scenario_id": scenario_id,
        "method": method,
        "metric": metric,
        "value": value,
        "relation": relation,
        "threshold": threshold,
        "passed": passed,
    })


def build_transport_decision(
    entries: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    parity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate preregistered gates and recommend one Bernstein--Moser variant."""
    rows = [diagnostic_row(entry) for entry in entries]
    variants = [str(item["id"]) for item in config["variants"]]
    scenarios = {str(item["id"]): item for item in config["scenarios"]}
    required = {
        scenario_id for scenario_id, scenario in scenarios.items()
        if scenario.get("role") == "selection"
    }
    thresholds = config["decision"]["thresholds"]
    candidate_summaries = []

    by_key = {
        (str(row["scenario_id"]), str(row["variant_id"]), str(row["method"])): row
        for row in rows
    }
    for variant_id in variants:
        checks: list[dict[str, Any]] = []
        residual_score = 0.0
        total_wall_time = 0.0
        source_runs = []
        for scenario_id in sorted(required):
            bm = by_key.get((scenario_id, variant_id, "oracle_j"))
            reference = by_key.get((scenario_id, variant_id, "oracle_transport"))
            for method, row in (("oracle_j", bm), ("oracle_transport", reference)):
                if row is None or row.get("status") != "completed":
                    checks.append({
                        "scenario_id": scenario_id,
                        "method": method,
                        "metric": "execution",
                        "value": None,
                        "relation": "completed",
                        "threshold": "completed",
                        "passed": False,
                    })
            if bm is None or reference is None:
                continue
            source_runs.extend([bm.get("run_dir"), reference.get("run_dir")])
            total_wall_time += float(bm.get("wall_time_seconds") or 0.0)
            total_wall_time += float(reference.get("wall_time_seconds") or 0.0)
            bm_residual = bm.get("finest_independent_residual")
            reference_residual = reference.get("finest_independent_residual")
            if bm_residual is not None:
                residual_score = max(residual_score, float(bm_residual))
            for metric, relation in (
                ("minimum_orientation_ratio", "min"),
                ("maximum_face_drift", "max"),
                ("maximum_cell_condition", "max"),
                ("maximum_mass_defect", "max"),
                ("heldout_divergence_error", "max"),
                ("curved_cell_refinement_disagreement", "max"),
                ("finest_independent_residual", "max"),
                ("analytic_density_normalization_disagreement", "max"),
            ):
                _check(
                    checks,
                    scenario_id=scenario_id,
                    method="oracle_j",
                    metric=metric,
                    value=bm.get(metric),
                    threshold=float(thresholds[metric]),
                    relation=relation,
                )
            for metric, relation in (
                ("minimum_orientation_ratio", "min"),
                ("maximum_face_drift", "max"),
                ("maximum_cell_condition", "max"),
                ("curved_cell_refinement_disagreement", "max"),
                ("reference_density_mass_error", "max"),
                ("analytic_density_normalization_disagreement", "max"),
            ):
                _check(
                    checks,
                    scenario_id=scenario_id,
                    method="oracle_transport",
                    metric=metric,
                    value=reference.get(metric),
                    threshold=float(thresholds[metric]),
                    relation=relation,
                )
            gap = (
                abs(float(bm_residual) - float(reference_residual))
                if bm_residual is not None and reference_residual is not None
                else None
            )
            _check(
                checks,
                scenario_id=scenario_id,
                method="paired",
                metric="maximum_reference_residual_gap",
                value=gap,
                threshold=float(thresholds["maximum_reference_residual_gap"]),
                relation="max",
            )
        candidate_summaries.append({
            "variant_id": variant_id,
            "passed_required_gates": bool(checks) and all(item["passed"] for item in checks),
            "worst_required_finest_residual": residual_score,
            "required_wall_time_seconds": total_wall_time,
            "checks": checks,
            "source_run_ids": [item for item in source_runs if item],
        })

    eligible = [item for item in candidate_summaries if item["passed_required_gates"]]
    selected = min(
        eligible,
        key=lambda item: (
            item["worst_required_finest_residual"],
            item["required_wall_time_seconds"],
            variants.index(item["variant_id"]),
        ),
        default=None,
    )

    stress_findings = []
    for scenario_id, scenario in scenarios.items():
        if scenario.get("role") != "stress":
            continue
        for variant_id in variants:
            for method in ("oracle_j", "oracle_transport"):
                row = by_key.get((scenario_id, variant_id, method))
                if row is not None:
                    stress_findings.append(row)

    parity_payload = dict(parity or {"status": "not_evaluated"})
    if selected is None:
        status = "no_transport_variant_passed"
    elif config["decision"].get("require_cpu_gpu_parity", True):
        if parity_payload.get("status") == "passed":
            status = "selected_for_production"
        elif parity_payload.get("status") == "failed":
            status = "blocked_cpu_gpu_parity"
        else:
            status = "provisional_pending_cpu_gpu_parity"
    else:
        status = "selected_for_production"

    selected_settings = None
    if selected is not None:
        selected_settings = next(
            item for item in config["variants"] if str(item["id"]) == selected["variant_id"]
        )
    rejected = []
    for item in candidate_summaries:
        if selected is not None and item["variant_id"] == selected["variant_id"]:
            continue
        failed = [
            f'{check["scenario_id"]}:{check["method"]}:{check["metric"]}'
            for check in item["checks"] if not check["passed"]
        ]
        rejected.append({
            "variant_id": item["variant_id"],
            "reason": (
                "failed preregistered gates: " + ", ".join(failed)
                if failed else "higher worst-case residual under the declared selection rule"
            ),
        })

    return {
        "status": status,
        "selected_transport": "bernstein_moser" if selected is not None else None,
        "selected_variant": selected["variant_id"] if selected is not None else None,
        "selected_settings": selected_settings,
        "selection_rule": (
            "Pass every gate on selection-role scenarios; minimize the worst finest "
            "independent curved-cell residual; break ties by measured wall time."
        ),
        "thresholds": dict(thresholds),
        "candidate_summaries": candidate_summaries,
        "rejected_variants": rejected,
        "reference_transport": {
            "kind": "triangle_rosenblatt",
            "role": "independent numerical reference; not a deployable live-density candidate",
        },
        "cpu_gpu_parity": parity_payload,
        "stress_findings": stress_findings,
        "limitations": [
            "Selection is restricted to M=3 controlled analytic densities.",
            "Radial kappa=4 and kappa=5 are stress cases and do not determine selection.",
            "Rosenblatt is an independently discretized numerical reference, not an exact symbolic map.",
            "No M=4 production transport is implied by this decision.",
        ],
    }


def write_diagnostic_csv(path: str | Path, entries: Sequence[Mapping[str, Any]]) -> Path:
    rows = [diagnostic_row(entry) for entry in entries]
    fields = list(rows[0]) if rows else [
        "status", "scenario_id", "variant_id", "method", "run_dir"
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return write_text_atomic(path, stream.getvalue())


def write_diagnostic_figure(
    path: str | Path,
    entries: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, Any] | None = None,
) -> Path:
    rows = [diagnostic_row(entry) for entry in entries if entry.get("status") == "completed"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    specifications = (
        ("finest_independent_residual", "finest independent residual", "log"),
        ("curved_cell_refinement_disagreement", "low/high evaluator disagreement", "log"),
        ("minimum_orientation_ratio", "minimum orientation ratio", "linear"),
        ("maximum_face_drift", "maximum face drift", "symlog"),
        ("maximum_mass_defect", "maximum mass defect (BM only)", "log"),
        ("maximum_cell_condition", "maximum cell condition", "log"),
        ("heldout_divergence_error", "held-out divergence error (BM only)", "log"),
        ("wall_time_seconds", "wall time (seconds)", "log"),
        ("peak_cuda_memory_gib", "peak allocated GPU memory (GiB)", "log"),
    )
    labels = sorted({
        f'{row["scenario_id"]}\n{row["variant_id"]}' for row in rows
    })
    positions = {label: index for index, label in enumerate(labels)}
    styles = {
        "oracle_j": ("o", "tab:blue", "Bernstein-Moser"),
        "oracle_transport": ("x", "tab:orange", "Rosenblatt reference"),
    }
    for axis, (metric, title, scale) in zip(axes.flat, specifications):
        for method, (marker, color, label) in styles.items():
            selected_rows = [row for row in rows if row["method"] == method]
            x_values, y_values = [], []
            for row in selected_rows:
                value = row.get(metric)
                if value is None:
                    continue
                x_values.append(positions[f'{row["scenario_id"]}\n{row["variant_id"]}'])
                y_values.append(float(value))
            axis.scatter(x_values, y_values, marker=marker, color=color, label=label)
        axis.set_title(title)
        axis.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=7)
        if scale == "log" and any(
            (row.get(metric) or 0.0) > 0.0 for row in rows
        ):
            axis.set_yscale("log")
        elif scale == "symlog":
            axis.set_yscale("symlog", linthresh=1e-15)
        threshold = _finite((thresholds or {}).get(metric))
        if threshold is not None:
            axis.axhline(threshold, color="tab:red", linestyle="--", linewidth=1.0,
                         label="preregistered threshold")
        axis.grid(True, which="both", alpha=0.25)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="upper center", ncol=2)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def decision_markdown(
    decision: Mapping[str, Any], *, artifact_name: str = "decision.json"
) -> str:
    lines = [
        "# M=3 transport-selection decision",
        "",
        f'**Status:** {decision["status"]}',
        "",
        f'**Selected transport:** {decision.get("selected_transport") or "none"}',
        "",
        f'**Selected resolution variant:** {decision.get("selected_variant") or "none"}',
        "",
        "## Candidate gate summary",
        "",
        "| Variant | Required gates | Worst finest residual | Required wall time (s) |",
        "| --- | --- | ---: | ---: |",
    ]
    for item in decision["candidate_summaries"]:
        lines.append(
            f'| {item["variant_id"]} | '
            f'{"PASS" if item["passed_required_gates"] else "FAIL"} | '
            f'{item["worst_required_finest_residual"]:.6g} | '
            f'{item["required_wall_time_seconds"]:.3f} |'
        )
    lines.extend([
        "",
        "## Selection rule",
        "",
        str(decision["selection_rule"]),
        "",
        "## CPU/GPU parity",
        "",
        f'Parity status: **{decision["cpu_gpu_parity"].get("status", "not_evaluated")}**.',
        "",
        "## Rejected variants",
        "",
    ])
    if decision["rejected_variants"]:
        lines.extend(
            f'- `{item["variant_id"]}`: {item["reason"]}'
            for item in decision["rejected_variants"]
        )
    else:
        lines.append("- None.")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f'- {item}' for item in decision["limitations"])
    lines.extend([
        "",
        "The machine-readable thresholds, checks, source run directories, selected "
        f"settings, stress findings, and parity evidence are in `{artifact_name}`.",
        "",
    ])
    return "\n".join(lines)


def write_decision_artifacts(
    directory: str | Path,
    entries: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    parity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target = Path(directory)
    decision = build_transport_decision(entries, config, parity=parity)
    write_json_atomic(target / "decision.json", decision)
    write_text_atomic(target / "DECISION.md", decision_markdown(decision))
    write_diagnostic_csv(target / "transport_diagnostics.csv", entries)
    write_diagnostic_figure(target / "transport_diagnostics.png", entries)
    return decision



_PARITY_METRICS = (
    "curved_cell_refinement_disagreement",
    "minimum_orientation_ratio",
    "maximum_cell_condition",
    "maximum_face_drift",
    "maximum_mass_defect",
    "heldout_divergence_error",
    "terminal_density_sup_error_on_evaluation_grid",
    "analytic_density_normalization_disagreement",
)


def compare_matched_bundles(
    cpu_bundle: str | Path,
    gpu_bundle: str | Path,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, Any]:
    """Compare source-indexed scalar diagnostics from matched CPU/GPU bundles."""
    import json

    cpu_path, gpu_path = Path(cpu_bundle), Path(gpu_bundle)
    cpu_entries = json.loads((cpu_path / "summary.json").read_text())
    gpu_entries = json.loads((gpu_path / "summary.json").read_text())
    cpu = {str(item["method"]): item for item in cpu_entries}
    gpu = {str(item["method"]): item for item in gpu_entries}
    checks = []
    for method in sorted(set(cpu) | set(gpu)):
        if method not in cpu or method not in gpu:
            checks.append({
                "method": method,
                "metric": "entry",
                "cpu": method in cpu,
                "gpu": method in gpu,
                "absolute_difference": None,
                "relative_difference": None,
                "passed": False,
            })
            continue
        metric_names = list(_PARITY_METRICS)
        cpu_residuals = cpu[method].get("independent_curved_cell_residuals", {})
        gpu_residuals = gpu[method].get("independent_curved_cell_residuals", {})
        metric_names.extend(
            f"independent_curved_cell_residuals.{key}"
            for key in sorted(set(cpu_residuals) | set(gpu_residuals), key=int)
        )
        for metric in metric_names:
            if metric.startswith("independent_curved_cell_residuals."):
                level = metric.rsplit(".", 1)[1]
                cpu_value = _finite(cpu_residuals.get(level))
                gpu_value = _finite(gpu_residuals.get(level))
            else:
                if metric not in cpu[method] and metric not in gpu[method]:
                    continue
                cpu_value = _finite(cpu[method].get(metric))
                gpu_value = _finite(gpu[method].get(metric))
            if cpu_value is None or gpu_value is None:
                passed = False
                absolute = relative = None
            else:
                absolute = abs(cpu_value - gpu_value)
                relative = absolute / max(abs(cpu_value), abs(gpu_value), 1e-300)
                passed = absolute <= absolute_tolerance + relative_tolerance * abs(cpu_value)
            checks.append({
                "method": method,
                "metric": metric,
                "cpu": cpu_value,
                "gpu": gpu_value,
                "absolute_difference": absolute,
                "relative_difference": relative,
                "passed": passed,
            })
    return {
        "status": "passed" if checks and all(item["passed"] for item in checks) else "failed",
        "cpu_bundle": str(cpu_path.resolve()),
        "gpu_bundle": str(gpu_path.resolve()),
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "maximum_absolute_difference": max(
            (item["absolute_difference"] for item in checks
             if item["absolute_difference"] is not None),
            default=None,
        ),
        "maximum_relative_difference": max(
            (item["relative_difference"] for item in checks
             if item["relative_difference"] is not None),
            default=None,
        ),
        "checks": checks,
    }

