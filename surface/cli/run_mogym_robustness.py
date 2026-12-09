"""Run the held-out five-seed MO-Gym population robustness campaign."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping

from surface.cli.run_mogym_method import METHODS, SOURCE_PATHS as METHOD_SOURCE_PATHS, run
from surface.runtime.artifacts import write_json_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest

STOCHASTIC_METHODS = {"umod", "moead", "nsga3", "smsemoa", "moead_awa"}
SOURCE_PATHS = (*METHOD_SOURCE_PATHS, "surface/cli/run_mogym_robustness.py")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def run_campaign(
    config: Mapping[str, Any], *, root: str | Path = ".",
    source_root: str | Path | None = None,
) -> Path:
    resolved, root = resolve_config(config), Path(root).resolve()
    source_root = root if source_root is None else Path(source_root).resolve()
    if resolved.get("benchmark") != "mogym_robustness":
        raise ValueError("runner requires benchmark=mogym_robustness")
    methods = [str(value).lower() for value in resolved.get("methods", [])]
    seeds = [int(value) for value in resolved.get("seeds", [])]
    if not methods or any(method not in STOCHASTIC_METHODS for method in methods):
        raise ValueError(f"methods must be a nonempty subset of {sorted(STOCHASTIC_METHODS)}")
    if len(seeds) != 5 or len(set(seeds)) != 5 or any(seed < 0 for seed in seeds):
        raise ValueError("robustness campaign requires five distinct nonnegative seeds")
    if int(resolved.get("seed", -1)) in seeds:
        raise ValueError("preliminary seed must remain disjoint from held-out robustness seeds")
    output_root = Path(resolved.get("campaign_output_root", "results/mogym_v35/robustness/_campaigns"))
    output_root = output_root if output_root.is_absolute() else root / output_root
    campaign = output_root / f"{_timestamp()}-{resolved.get('tag', 'mogym-robustness')}"
    campaign.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(campaign / "config.resolved.yaml", resolved)
    write_json_atomic(campaign / "manifest.json", RunManifest.create(
        resolved, root=source_root, source_paths=SOURCE_PATHS,
    ).as_dict())
    rows: list[dict[str, Any]] = []
    for method in methods:
        for seed in seeds:
            child = {
                **resolved,
                "benchmark": "mogym_method",
                "method": method,
                "seed": seed,
                "tag": f"{resolved.get('tag', 'mogym-robustness')}-{method}-seed{seed}",
                "implementation_status": "heldout_five_seed_common_policy_objective_robustness",
            }
            child.pop("methods", None)
            child.pop("seeds", None)
            row = {"method": method, "seed": seed}
            try:
                run_dir = run(child, root=root, source_root=source_root)
                admission = json.loads((run_dir / "admission.json").read_text())
                metrics = json.loads((run_dir / "metrics.json").read_text())
                row.update(
                    status="completed",
                    admitted=bool(admission["admitted"]),
                    run_dir=str(run_dir),
                    wall_time_seconds=float(metrics["wall_time_seconds"]),
                    objective_evaluations=int(metrics["work"]["objective_evaluations"]),
                )
            except Exception as error:
                row.update(
                    status="failed",
                    admitted=False,
                    error_type=type(error).__name__,
                    error_message=str(error),
                )
            rows.append(row)
            write_json_atomic(campaign / "matrix_status.json", rows)
    summary = {
        "schema_version": "mogym-v35-heldout-five-seed-robustness-v1",
        "environment": resolved["environment"],
        "methods": methods,
        "seeds": seeds,
        "preliminary_seed_excluded": int(resolved.get("seed", 7)),
        "expected_cells": len(methods) * len(seeds),
        "completed_cells": sum(row["status"] == "completed" for row in rows),
        "admitted_cells": sum(bool(row.get("admitted")) for row in rows),
        "failed_cells": sum(row["status"] == "failed" for row in rows),
        "deterministic_anchor_policy": (
            "Reuse the frozen seed-7 exact SURFACE and Uniform rows; exact solvers "
            "contain no optimizer-seed stochasticity and are not replicated as uncertainty."
        ),
        "rows": rows,
    }
    write_json_atomic(campaign / "summary.json", summary)
    if summary["failed_cells"]:
        raise RuntimeError(
            f"{summary['failed_cells']} robustness cells failed; see {campaign}"
        )
    return campaign


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    arguments = parser.parse_args(argv)
    print(run_campaign(
        load_and_resolve(arguments.config),
        root=arguments.root,
        source_root=arguments.source_root,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
