"""Aggregate the matched DTLZ2 M=4 three-round oracle-J array."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = sorted(args.root.glob("p*/*-seed7/results.json"))
    if len(files) != 4:
        raise RuntimeError(f"expected four oracle-J results, found {len(files)}")
    rows = []
    for path in files:
        payload = json.loads(path.read_text())
        for source in payload["rows"]:
            rows.append({
                "partition_level": payload["partition_level"],
                "free_probes": payload["free_probes"],
                "returned_points": payload["returned_points"],
                "round": source["round"],
                "exact_j_curved_r_pf": source["exact_j_curved_r_pf"],
                "exact_j_uncertainty_4se": source["exact_j_uncertainty_4se"],
                "exact_j_upper_bound": source["exact_j_upper_bound"],
                "heldout_divergence_error": source["heldout_divergence_error"],
                "minimum_orientation_ratio": source["minimum_orientation_ratio"],
                "maximum_cell_condition": source["maximum_cell_condition"],
                "maximum_face_drift": source["maximum_face_drift"],
                "flat_mass_residual": source["flat_mass_residual"],
                "flat_mass_cv": source["flat_mass_cv"],
                "source": str(path.resolve()),
            })
    rows.sort(key=lambda row: (row["round"], row["partition_level"]))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(args.output / "summary.json", {
        "schema_version": "m4-oracle-j-three-round-analysis-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    })
    fields = list(rows[0])
    with (args.output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    lines = [
        "# DTLZ2 M=4 matched three-round oracle-J control", "",
        "| round | p | free N | exact-J R_PF | 4SE | upper | divergence | orientation | condition | flat CV |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['round']} | {row['partition_level']} | {row['free_probes']} | "
            f"{row['exact_j_curved_r_pf']:.6g} | {row['exact_j_uncertainty_4se']:.3g} | "
            f"{row['exact_j_upper_bound']:.6g} | {row['heldout_divergence_error']:.6g} | "
            f"{row['minimum_orientation_ratio']:.6g} | {row['maximum_cell_condition']:.6g} | "
            f"{row['flat_mass_cv']:.6g} |"
        )
    write_text_atomic(args.output / "REPORT.md", "\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
