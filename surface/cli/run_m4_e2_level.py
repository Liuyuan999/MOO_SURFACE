"""Run one independently schedulable cache-free DTLZ2 M=4 E.2 level."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from surface.cli.run_priority_smoke import run_suite
from surface.runtime.config import load_and_resolve


def run_level(
    config: dict, *, partition_level: int, root: Path,
    source_root: Path | None,
) -> Path:
    if partition_level < 2:
        raise ValueError("M=4 E.2 partition level must be at least two")
    allowed = config.get("partition_levels")
    if allowed is not None and partition_level not in allowed:
        raise ValueError(f"partition level {partition_level} is not registered")
    child = deepcopy(config)
    child.pop("partition_levels", None)
    child["reference_partitions"] = {"4": partition_level}
    child["tag"] = f"{config['tag']}-p{partition_level}"
    returned = (partition_level + 1) * (partition_level + 2) * (
        partition_level + 3
    ) // 6
    child["protocol"] = {
        **child.get("protocol", {}),
        "parent_ladder": config["tag"],
        "partition_level": partition_level,
        "returned_points": returned,
        "free_probes": returned - 4,
        "independently_scheduled_level": True,
    }
    return run_suite(child, root=root, source_root=source_root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--partition-level", required=True, type=int)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    print(run_level(
        load_and_resolve(args.config), partition_level=args.partition_level,
        root=args.root.resolve(),
        source_root=(
            None if args.source_root is None else args.source_root.resolve()
        ),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
