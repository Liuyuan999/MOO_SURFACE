"""Independent exact-J curved-cell analysis for the M=4 three-round study."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from surface.cli.run_transport_m4 import AnalyticDensityM4
from surface.geometry.reconstruction_nd import LocalWendlandP2ND
from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.transport.bernstein_moser_m4 import MoserMapM4
from surface.transport.cuda_certificate_m4 import (
    BatchedTorchMoserMapM4,
    pullback_cell_masses_m4_cuda,
    tensorize_density_m4,
)
from surface.transport.density_m4 import ContinuousReconstructionDensityM4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(run: Path):
    state_path = run / "terminal_transport_state.npz"
    with np.load(state_path) as state:
        reconstructions = tuple(
            LocalWendlandP2ND(nodes, values, stencil_size=21, support_multiple=3.0)
            for nodes, values in zip(
                np.asarray(state["reconstruction_nodes"], dtype=float),
                np.asarray(state["reconstruction_values"], dtype=float),
            )
        )
        density = ContinuousReconstructionDensityM4(
            reconstructions=reconstructions,
            normalizers=tuple(np.asarray(state["density_normalizers"], dtype=float)),
            normalization_disagreements=tuple(np.asarray(
                state["density_normalization_disagreements"], dtype=float,
            )),
            alpha=float(state["alpha"]),
            finite_difference_step=float(state["density_finite_difference_step"]),
        )
        map_ = MoserMapM4(
            degree=int(state["degree"]),
            coefficients=np.asarray(state["coefficients"], dtype=float),
            density=density,
            flow_steps=int(state["flow_steps"]),
            uniform_density=float(state["uniform_density"]),
            device="cuda",
            batch_size=65536,
        )
    return state_path, density, map_


def _level(config: dict) -> int:
    source = str(config["provenance"]["source_suite"])
    return int(source.rsplit("-p", 1)[1])


def _analyze_run(run: Path, *, samples: int, scrambles: int, seed: int) -> dict:
    config_path = run / "config.resolved.yaml"
    config = yaml.safe_load(config_path.read_text())
    level = _level(config)
    mesh = tetrahedral_lattice(level)
    state_path, reconstructed, map_ = _load(run)
    device = torch.device("cuda")
    reconstructed_tensor = tensorize_density_m4(reconstructed, device=device)
    map_tensor = BatchedTorchMoserMapM4.from_registered(
        map_, reconstructed_tensor, device="cuda", batch_size=65536,
    )
    exact = AnalyticDensityM4(
        kind="dtlz2", kappa=0.0,
        delta=float(config["shared_scalarized"]["delta"]),
        samples=262144, seed=seed + 10000 + level,
    )
    exact_tensor = tensorize_density_m4(exact, device=device)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    masses = []
    for scramble in range(scrambles):
        values = pullback_cell_masses_m4_cuda(
            map_tensor, mesh, exact_tensor, samples=samples,
            seed=seed + 1000 * level + scramble, device="cuda",
        )
        masses.append(values.cpu().numpy())
    elapsed = time.perf_counter() - started
    mass_array = np.asarray(masses)
    mean_mass = np.mean(mass_array, axis=0)
    scaled = mean_mass / np.mean(mean_mass)
    residual = float(np.max(np.abs(scaled - 1.0)))
    normalized_each = mass_array / np.mean(mass_array, axis=1, keepdims=True)
    standard_error = np.std(normalized_each, axis=0, ddof=1) / np.sqrt(scrambles)
    uncertainty_4se = float(4.0 * np.max(standard_error))
    per_scramble = np.max(np.abs(normalized_each - 1.0), axis=1)
    metadata = json.loads((run / "method_metadata.json").read_text())
    transport = metadata["transport_certificates"][-1]
    return {
        "partition_level": level,
        "free_probes": int(len(mesh.uvw) - 4),
        "returned_points": int(len(mesh.uvw)),
        "reference_cells": int(len(mesh.tetrahedra)),
        "run_dir": str(run.resolve()),
        "terminal_state_sha256": _sha256(state_path),
        "config_sha256": _sha256(config_path),
        "rounds": len(reconstructed.reconstructions),
        "alpha": float(reconstructed.alpha),
        "exact_j_curved_r_pf": residual,
        "exact_j_uncertainty_4se": uncertainty_4se,
        "exact_j_upper_bound": residual + uncertainty_4se,
        "exact_j_per_scramble_r_pf": per_scramble.tolist(),
        "exact_j_density_normalization_disagreement": float(
            exact.normalization_disagreement
        ),
        "transport_target_curved_r_pf": float(
            transport["independent_mass_residual_high"]
        ),
        "heldout_divergence_error": float(transport["heldout_divergence_error"]),
        "minimum_orientation_ratio": float(transport["minimum_orientation_ratio"]),
        "maximum_cell_condition": float(transport["maximum_cell_condition"]),
        "maximum_face_drift": float(transport["maximum_face_drift"]),
        "samples_per_cell_per_scramble": samples,
        "scrambles": scrambles,
        "seeds": [seed + 1000 * level + i for i in range(scrambles)],
        "wall_time_seconds": elapsed,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--scrambles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=72007)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this post-analysis")
    runs = sorted(args.root.glob("dtlz2/m4/surface/*-seed7"))
    if len(runs) != 4:
        raise RuntimeError(f"expected four completed runs, found {len(runs)}")
    rows = sorted(
        (_analyze_run(run, samples=args.samples, scrambles=args.scrambles, seed=args.seed)
         for run in runs),
        key=lambda row: row["partition_level"],
    )
    payload = {
        "schema_version": "m4-three-round-alpha1-exact-j-curved-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(args.root.resolve()),
        "interpretation": (
            "Exact analytic DTLZ2 J integrated over the complete terminal numerical "
            "Moser map; independent of reconstruction/collocation samples."
        ),
        "rows": rows,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "exact_j_curved_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# M=4 three-round alpha=1 exact-J curved-cell analysis", "",
        "| p | free N | exact-J R_PF | 4SE | upper | target-mass R_PF | divergence | orientation | condition |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['partition_level']} | {row['free_probes']} | "
            f"{row['exact_j_curved_r_pf']:.6g} | {row['exact_j_uncertainty_4se']:.3g} | "
            f"{row['exact_j_upper_bound']:.6g} | {row['transport_target_curved_r_pf']:.6g} | "
            f"{row['heldout_divergence_error']:.6g} | {row['minimum_orientation_ratio']:.6g} | "
            f"{row['maximum_cell_condition']:.6g} |"
        )
    lines += ["", "The exact-J mass evaluation uses four independent scrambles and 64 samples per cell per scramble."]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
