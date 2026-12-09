"""Run the conditional DTLZ2 M=4 E.2 resolution/iteration sweep."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import yaml

from surface.cli.run_priority_smoke import run_suite
from surface.runtime.artifacts import write_json_atomic, write_yaml_atomic
from surface.runtime.config import load_and_resolve


def run(config: dict, *, root: Path, source_root: Path | None) -> Path:
    levels = config.get("partition_levels")
    if not isinstance(levels, list) or len(levels) < 3:
        raise ValueError("partition_levels must contain at least three levels")
    if any(not isinstance(level, int) or level < 2 for level in levels):
        raise ValueError("M=4 E.2 partition levels must be integers >= 2")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    sweep = root / "results" / "controlled_e2_m4" / "_sweeps" / (
        f"{stamp}-{config['tag']}"
    )
    sweep.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(sweep / "config.resolved.yaml", config)
    suites = []
    for level in levels:
        child = deepcopy(config)
        child.pop("partition_levels")
        child["reference_partitions"] = {"4": level}
        child["tag"] = f"{config['tag']}-p{level}"
        child["protocol"] = {
            **child.get("protocol", {}),
            "parent_sweep": config["tag"],
            "partition_level": level,
            "returned_points": (level + 1) * (level + 2) * (level + 3) // 6,
            "free_probes": (level + 1) * (level + 2) * (level + 3) // 6 - 4,
        }
        suite = run_suite(child, root=root, source_root=source_root)
        suites.append({
            "partition_level": level,
            "returned_points": child["protocol"]["returned_points"],
            "free_probes": child["protocol"]["free_probes"],
            "suite": str(suite.resolve()),
        })
        write_json_atomic(sweep / "index.partial.json", suites)
    write_json_atomic(sweep / "index.json", {
        "schema_version": "dtlz2-m4-e2-sweep-v1",
        "status": "complete",
        "suites": suites,
    })
    return sweep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run(
        load_and_resolve(args.config),
        root=args.root.resolve(),
        source_root=None if args.source_root is None else args.source_root.resolve(),
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
