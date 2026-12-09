"""Pinned official MO-Gymnasium environment adapter.

This module constructs environments only. It does not claim to implement the
required KL-regularized soft-value or PPO scalarized solvers.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version

import mo_gymnasium as mo_gym


OFFICIAL_VERSION = "1.3.2"
ENVIRONMENTS = {
    "deep_sea_treasure": "deep-sea-treasure-v0",
    "resource_gathering": "resource-gathering-v0",
    "fruit_tree": "fruit-tree-v0",
    "minecart": "minecart-v0",
    "water_reservoir": "water-reservoir-v0",
}


@dataclass(frozen=True)
class MOGymProvenance:
    package: str
    package_version: str
    environment_id: str


def make_environment(name: str, **kwargs):
    """Create a named official environment only at the pinned package version."""
    installed = version("mo-gymnasium")
    if installed != OFFICIAL_VERSION:
        raise RuntimeError(
            f"MO-Gymnasium version {installed} is installed; this adapter requires "
            f"{OFFICIAL_VERSION}. Update the manifest before using another version."
        )
    try:
        env_id = ENVIRONMENTS[name]
    except KeyError as exc:
        raise KeyError(f"unsupported MO-Gymnasium benchmark: {name}") from exc
    return mo_gym.make(env_id, **kwargs)


def provenance(name: str) -> MOGymProvenance:
    return MOGymProvenance("mo-gymnasium", OFFICIAL_VERSION, ENVIRONMENTS[name])
