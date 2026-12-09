"""Immutable run provenance, including resolved-config and source hashes."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import config_digest, resolve_config


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hashes(root: str | Path, relative_paths: Iterable[str | Path]) -> dict[str, str]:
    """SHA-256 hashes for explicitly selected, tracked run inputs."""
    root_path = Path(root).resolve()
    hashes: dict[str, str] = {}
    for relative in relative_paths:
        path = (root_path / relative).resolve()
        if root_path not in path.parents and path != root_path:
            raise ValueError(f"source path escapes root: {relative}")
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[str(path.relative_to(root_path))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


@dataclass(frozen=True)
class RunManifest:
    created_utc: str
    config_sha256: str
    python: str
    platform: str
    git_commit: str | None
    source_sha256: dict[str, str]
    implementation_status: str

    @classmethod
    def create(
        cls, config: Mapping[str, Any], *, root: str | Path,
        source_paths: Iterable[str | Path] = (),
    ) -> "RunManifest":
        resolved = resolve_config(config)
        root_path = Path(root).resolve()
        return cls(
            created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            config_sha256=config_digest(resolved),
            python=sys.version.split()[0],
            platform=platform.platform(),
            git_commit=_git_commit(root_path),
            source_sha256=source_hashes(root_path, source_paths),
            implementation_status=str(resolved.get("implementation_status", "unspecified")),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
