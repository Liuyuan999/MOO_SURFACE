"""Combine append-only development suites without rerunning completed methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from surface.evaluation.development_report import build_development_report
from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _key(row: dict[str, Any]) -> tuple[str, int, str, int]:
    return (
        str(row["benchmark"]), int(row["objectives"]),
        str(row["method"]), int(row["seed"]),
    )


def combine_development_suites(
    base_suite: Path, override_suites: list[Path], output: Path,
) -> Path:
    """Replace matching base cells with later suites and build one report.

    The override configuration defines the retained benchmark/objective scope.
    Child artifacts remain immutable in their original run directories; the
    combined suite stores only a source index and aggregate analysis.
    """
    if not override_suites:
        raise ValueError("at least one override suite is required")
    if output.exists():
        raise FileExistsError(output)

    base_config = yaml.safe_load((base_suite / "config.resolved.yaml").read_text())
    override_configs = [
        yaml.safe_load((suite / "config.resolved.yaml").read_text())
        for suite in override_suites
    ]
    scope = {
        (str(problem["name"]), int(objectives))
        for config in override_configs
        for problem in config["problems"]
        for objectives in problem["objectives"]
    }
    seeds = tuple(int(seed) for seed in override_configs[0]["seeds"])
    if any(tuple(int(seed) for seed in config["seeds"]) != seeds for config in override_configs):
        raise ValueError("override suites use different seed ledgers")

    selected: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for row in _load_json(base_suite / "matrix_status.json"):
        if (str(row["benchmark"]), int(row["objectives"])) in scope and int(row["seed"]) in seeds:
            selected[_key(row)] = row
    for suite in override_suites:
        for row in _load_json(suite / "matrix_status.json"):
            if (str(row["benchmark"]), int(row["objectives"])) in scope and int(row["seed"]) in seeds:
                selected[_key(row)] = row

    rows = [selected[key] for key in sorted(selected)]
    methods = list(base_config["methods"])
    observed_methods = {str(row["method"]) for row in rows}
    methods = [method for method in methods if method in observed_methods]
    for config in override_configs:
        for method in config["methods"]:
            if method in observed_methods and method not in methods:
                methods.append(method)

    expected = len(scope) * len(methods) * len(seeds)
    if len(rows) != expected:
        raise RuntimeError(
            f"combined matrix has {len(rows)} cells; expected {expected} "
            f"for {len(scope)} tasks, {len(methods)} methods, and {len(seeds)} seeds"
        )

    config = dict(base_config)
    config.update({
        "tag": output.name,
        "methods": methods,
        "seeds": list(seeds),
        "problems": override_configs[-1]["problems"],
        "combined_source_suites": [
            str(base_suite.resolve()),
            *(str(suite.resolve()) for suite in override_suites),
        ],
    })
    output.mkdir(parents=True, exist_ok=False)
    write_text_atomic(output / "config.resolved.yaml", yaml.safe_dump(config, sort_keys=False))
    write_json_atomic(output / "matrix_status.json", rows)
    write_json_atomic(output / "source_index.json", {
        "base_suite": str(base_suite.resolve()),
        "override_suites": [str(suite.resolve()) for suite in override_suites],
        "cells": len(rows),
        "child_run_directories": [row["run_dir"] for row in rows],
    })
    build_development_report(output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-suite", required=True, type=Path)
    parser.add_argument("--override-suite", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(combine_development_suites(
        args.base_suite.resolve(),
        [path.resolve() for path in args.override_suite],
        args.output.resolve(),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
