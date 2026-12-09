"""Matched three-round exact-J transport control for DTLZ2 M=4.

Each round solves the same analytic-density Moser problem and applies the map
to the fixed equal-volume reference mesh.  Maps are not composed: oracle-J has
no reconstruction recursion, so composition would over-transport the target.
Repeated rounds measure numerical transport repeatability under the same
round/seed/warm-start schedule as the faithful SURFACE campaign.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from surface.cli.run_transport_m4 import AnalyticDensityM4
from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.transport.bernstein_moser_m4 import BernsteinMoserM4, certify_m4
from surface.transport.cuda_certificate_m4 import (
    BatchedTorchMoserMapM4,
    pullback_cell_masses_m4_cuda,
    tensorize_density_m4,
)


def _four_scramble_certificate(map_, mesh, density, *, samples: int, seed: int) -> dict:
    tensor_density = tensorize_density_m4(density, device=torch.device("cuda"))
    tensor_map = BatchedTorchMoserMapM4.from_registered(
        map_, tensor_density, device="cuda", batch_size=65536,
    )
    masses = []
    with torch.inference_mode():
        for index in range(4):
            masses.append(pullback_cell_masses_m4_cuda(
                tensor_map, mesh, tensor_density, samples=samples,
                seed=seed + index, device="cuda",
            ).cpu().numpy())
    array = np.asarray(masses)
    normalized = array / np.mean(array, axis=1, keepdims=True)
    mean_mass = np.mean(array, axis=0)
    residual = float(np.max(np.abs(mean_mass / np.mean(mean_mass) - 1.0)))
    standard_error = np.std(normalized, axis=0, ddof=1) / 2.0
    uncertainty = float(4.0 * np.max(standard_error))
    return {
        "exact_j_curved_r_pf": residual,
        "exact_j_uncertainty_4se": uncertainty,
        "exact_j_upper_bound": residual + uncertainty,
        "exact_j_per_scramble_r_pf": np.max(
            np.abs(normalized - 1.0), axis=1,
        ).tolist(),
        "exact_j_scrambles": 4,
        "exact_j_samples_per_cell_per_scramble": samples,
        "exact_j_scramble_seeds": [seed + index for index in range(4)],
    }


def run(config: dict, *, level: int, root: Path) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError("the matched oracle-J campaign requires CUDA")
    if level not in tuple(int(value) for value in config["partition_levels"]):
        raise ValueError(f"unregistered partition level {level}")
    settings = config["transport"]
    mesh = tetrahedral_lattice(level)
    density = AnalyticDensityM4(
        kind="dtlz2", kappa=0.0, delta=float(config["delta"]),
        samples=int(config["normalization_samples"]),
        seed=int(config["seed"]) + 9000 + level,
    )
    solver = BernsteinMoserM4(
        degree=int(settings["degree"]),
        collocation_points=int(settings["collocation_points"]),
        flow_steps=int(settings["flow_steps"]),
        regularization=float(settings["regularization"]),
        linear_solver=str(settings["linear_solver"]),
        device="cuda",
        collocation_scheme=str(settings["collocation_scheme"]),
        enforce_s4=bool(settings["enforce_s4"]),
        lsqr_atol=float(settings["lsqr_atol"]),
        lsqr_btol=float(settings["lsqr_btol"]),
        batch_size=int(settings["batch_size"]),
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / config["artifact_namespace"] / f"p{level}" / f"{stamp}-seed{config['seed']}"
    output.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(output / "config.resolved.yaml", {**config, "partition_level": level})
    rows, previous, terminal_map = [], None, None
    started = time.perf_counter()
    for round_index in range(int(config["rounds"])):
        round_started = time.perf_counter()
        terminal_map, fit = solver.fit(
            density, seed=int(config["seed"]) + 41001 + round_index,
            initial_coefficients=previous,
        )
        previous = terminal_map.coefficients.copy()
        fit_seconds = time.perf_counter() - round_started
        certificate = certify_m4(
            terminal_map, mesh, density,
            samples=tuple(int(value) for value in config["certificate_samples"]),
            seed=int(config["seed"]) + 51001 + 2 * round_index,
        )
        independent = _four_scramble_certificate(
            terminal_map, mesh, density,
            samples=int(config["exact_j_samples_per_cell"]),
            seed=int(config["seed"]) + 61001 + 10 * round_index,
        )
        transported = terminal_map.apply(mesh.uvw)
        transported[mesh.corner_indices] = mesh.uvw[mesh.corner_indices]
        row = {
            "round": round_index + 1,
            "fit_wall_time_seconds": fit_seconds,
            "cumulative_wall_time_seconds": time.perf_counter() - started,
            **fit, **certificate, **independent,
        }
        rows.append(row)
        write_npz_atomic(
            output / f"round-{round_index + 1:04d}.npz",
            reference_vertices=mesh.uvw,
            tetrahedra=mesh.tetrahedra,
            transported_vertices=transported,
            coefficients=previous,
        )
        write_json_atomic(output / f"round-{round_index + 1:04d}.json", row)
        write_json_atomic(output / "results.partial.json", rows)
        print(json.dumps({
            "event": "oracle_j_round_complete", "level": level,
            "round": round_index + 1,
            "exact_j_curved_r_pf": independent["exact_j_curved_r_pf"],
            "heldout_divergence_error": fit["heldout_divergence_error"],
        }), flush=True)
    assert terminal_map is not None
    payload = {
        "schema_version": "m4-oracle-j-three-round-v1",
        "scientific_role": "exact_density_finite_transport_control",
        "map_application": "each round maps the fixed equal-volume reference mesh; maps are not composed",
        "partition_level": level,
        "free_probes": int(len(mesh.free_indices)),
        "returned_points": int(len(mesh.uvw)),
        "reference_cells": int(len(mesh.tetrahedra)),
        "density_normalization_disagreement": density.normalization_disagreement,
        "rows": rows,
    }
    write_json_atomic(output / "results.json", payload)
    write_npz_atomic(
        output / "terminal_transport_state.npz",
        degree=np.asarray(settings["degree"]), coefficients=terminal_map.coefficients,
        uniform_density=np.asarray(terminal_map.uniform_density),
        flow_steps=np.asarray(settings["flow_steps"]),
        analytic_kind=np.asarray("dtlz2"), delta=np.asarray(config["delta"]),
        analytic_normalizer=np.asarray(density.normalizer),
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--partition-level", required=True, type=int)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    print(run(config, level=args.partition_level, root=args.root.resolve()))


if __name__ == "__main__":
    main()
