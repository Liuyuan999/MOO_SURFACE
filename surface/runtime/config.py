"""Configuration loading, normalization, and deliberately small validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """A configuration cannot be interpreted by the shared run protocol."""


def _json_value(value: Any, path: str = "config") -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not (float("-inf") < value < float("inf")):
            raise ConfigError(f"{path} must not contain non-finite floats")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigError(f"{path} contains a non-string key")
            normalized[key] = _json_value(item, f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise ConfigError(f"{path} has unsupported value type {type(value).__name__}")


def _positive_integer(config: Mapping[str, Any], key: str) -> None:
    if key not in config:
        return
    value = config[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{key} must be a positive integer")


def resolve_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return an immutable-by-convention JSON-safe resolved config.

    The function validates only cross-benchmark invariants.  Benchmark adapters
    own their formulation-specific schema, preventing the runtime layer from
    silently choosing assumptions for an external method.
    """
    config = _json_value(raw)
    if not isinstance(config, dict):
        raise ConfigError("top-level configuration must be a mapping")
    benchmark = config.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark:
        raise ConfigError("benchmark must be a non-empty string")
    for key in ("rounds", "density_cache_level", "reconstruction_stencil"):
        value = config.get(key)
        if isinstance(value, list):
            if (not value or any(
                    not isinstance(item, int) or isinstance(item, bool) or item < 1
                    for item in value
            ) or len(set(value)) != len(value)):
                raise ConfigError(f"{key} sweep must be a non-empty unique list of positive integers")
        else:
            _positive_integer(config, key)
    for key in ("free_probes", "grid_size"):
        _positive_integer(config, key)
    if "mesh_level" in config:
        levels = config["mesh_level"]
        if isinstance(levels, list):
            if (not levels or any(
                    not isinstance(level, int) or isinstance(level, bool) or level < 1
                    for level in levels
            ) or len(set(levels)) != len(levels)):
                raise ConfigError("mesh_level sweep must be a non-empty unique list of positive integers")
        else:
            _positive_integer(config, "mesh_level")
    if "alpha" in config:
        alpha = config["alpha"]
        values = alpha if isinstance(alpha, list) else [alpha]
        if (not values or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not 0.0 < value <= 1.0 for value in values
        ) or (isinstance(alpha, list) and len(set(values)) != len(values))):
            raise ConfigError("alpha must be in (0, 1] or a non-empty unique sweep list")
    if "delta" in config and (not isinstance(config["delta"], (int, float)) or not 0.0 <= config["delta"] < 1.0 / 3.0):
        raise ConfigError("delta must be in [0, 1/3)")
    if "mesh_level" in config:
        method = config.get("method", "surface")
        allowed_methods = {"surface", "uniform", "oracle_j", "oracle_transport"}
        if method not in allowed_methods:
            raise ConfigError("M=3 method must be surface, uniform, oracle_j, or oracle_transport")
        comparison = config.get("comparison")
        methods = comparison.get("methods") if isinstance(comparison, dict) else None
        if methods is not None:
            if (not isinstance(methods, list) or not methods
                    or any(item not in allowed_methods for item in methods)
                    or len(set(methods)) != len(methods)):
                raise ConfigError("comparison.methods must be a non-empty unique list of M=3 methods")
        selected_methods = set(methods or (method,))
        oracle_methods = selected_methods & {"oracle_j", "oracle_transport"}
        controlled_oracle_benchmarks = {"dtlz2_m3", "radial_m3", "quadratic_ls_m3"}
        if oracle_methods and benchmark not in controlled_oracle_benchmarks:
            raise ConfigError(
                "oracle_j and oracle_transport are analytic controlled-benchmark "
                "diagnostics, not general benchmark baselines"
            )
        mesh_level = config["mesh_level"]
        if "free_probes" in config and isinstance(mesh_level, int):
            expected_free = (mesh_level + 1) * (mesh_level + 2) // 2 - 3
            if config["free_probes"] != expected_free:
                raise ConfigError(
                    f"free_probes must equal {expected_free} for mesh_level={mesh_level}"
                )
        if selected_methods & {"surface", "oracle_j"}:
            transport = config.get("transport")
            if not isinstance(transport, dict):
                raise ConfigError("surface and oracle_j M=3 configurations require a transport mapping")
            for key in ("degree", "collocation_points", "flow_steps", "certificate_subdivisions"):
                if key not in transport:
                    raise ConfigError(f"transport.{key} must be explicitly frozen")
                _positive_integer(transport, key)
        if "oracle_j" in selected_methods:
            oracle = config.get("oracle")
            if (not isinstance(oracle, dict)
                    or not isinstance(oracle.get("analytic_normalization_quadrature_order"), int)):
                raise ConfigError("oracle_j analytic normalization order must be explicitly frozen")
        if "oracle_transport" in selected_methods:
            oracle = config.get("oracle")
            reference = oracle.get("reference_transport") if isinstance(oracle, dict) else None
            if not isinstance(reference, dict) or reference.get("kind") != "triangle_rosenblatt":
                raise ConfigError(
                    "oracle_transport requires oracle.reference_transport.kind=triangle_rosenblatt"
                )
            if not isinstance(oracle.get("analytic_normalization_quadrature_order"), int):
                raise ConfigError("oracle analytic normalization order must be explicitly frozen")
            for key in ("marginal_grid_size", "quadrature_order", "inverse_iterations"):
                if key not in reference:
                    raise ConfigError(f"oracle.reference_transport.{key} must be explicitly frozen")
        evaluation = config.get("evaluation")
        if not isinstance(evaluation, dict):
            raise ConfigError("M=3 configurations require an evaluation mapping")
        levels = evaluation.get("curved_cell_subdivisions")
        if not isinstance(levels, list) or len(levels) < 2 or any(not isinstance(level, int) or level < 1 for level in levels):
            raise ConfigError("M=3 evaluation needs at least two positive curved-cell subdivision levels")
        trajectory_level = evaluation.get("trajectory_curved_cell_subdivision", levels[0])
        if not isinstance(trajectory_level, int) or isinstance(trajectory_level, bool) or trajectory_level < 1:
            raise ConfigError("evaluation.trajectory_curved_cell_subdivision must be positive")
    return config


def canonical_json(config: Mapping[str, Any]) -> str:
    return json.dumps(resolve_config(config), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_digest(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def load_and_resolve(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        raw = yaml.safe_load(handle)
    return resolve_config(raw)
