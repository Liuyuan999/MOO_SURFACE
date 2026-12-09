"""Status-preserving report-row construction from completed artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from surface.evaluation.reports import ReportRow, markdown_table

from .evaluate import load_evaluation


def report_runs(run_directories: Sequence[str | Path], metric_names: Sequence[str]) -> str:
    rows: list[ReportRow] = []
    for directory in run_directories:
        payload = load_evaluation(directory)
        manifest, metrics = payload["manifest"], payload["metrics"]
        rows.append(ReportRow(
            benchmark=str(Path(directory).name),
            method=str(metrics.get("method", "unspecified")),
            status=str(metrics.get("implementation_status", manifest["implementation_status"])),
            metrics=metrics,
        ))
    return markdown_table(rows, metric_names)
