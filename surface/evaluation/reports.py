"""Status-aware, dependency-free result-table rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ReportRow:
    benchmark: str
    method: str
    status: str
    metrics: Mapping[str, float | str]


def markdown_table(rows: Sequence[ReportRow], metric_names: Sequence[str]) -> str:
    """Render a table that always exposes the declared result status."""
    columns = ("benchmark", "method", "status", *metric_names)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        values: list[str] = [row.benchmark, row.method, row.status]
        for name in metric_names:
            value = row.metrics.get(name, "—")
            values.append(f"{value:.8g}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"
