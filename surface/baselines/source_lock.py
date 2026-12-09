"""Revision checks shared by source-based external baseline adapters."""

from __future__ import annotations

from pathlib import Path
import subprocess


class ExternalBaselineBlocked(RuntimeError):
    """A reproducibility prerequisite is absent; this is not an algorithm failure."""


def _metadata_head(path: Path) -> str | None:
    """Read a simple repository HEAD when the cluster image omits git."""
    git_dir = path / ".git"
    if not git_dir.is_dir():
        return None
    try:
        head = (git_dir / "HEAD").read_text().strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        reference = head[5:].strip()
        loose = git_dir / reference
        if loose.is_file():
            head = loose.read_text().strip()
        else:
            packed = (git_dir / "packed-refs").read_text().splitlines()
            prefix = f" {reference}"
            head = next((line.split()[0] for line in packed if line.endswith(prefix)), "")
    hexadecimal = set("0123456789abcdef")
    return head if len(head) == 40 and set(head.lower()) <= hexadecimal else None


def require_git_revision(root: str | Path, expected: str, *, git: str = "git") -> str:
    path = Path(root).resolve()
    if not path.is_dir():
        raise ExternalBaselineBlocked(f"external source directory does not exist: {path}")
    try:
        result = subprocess.run(
            [git, "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        actual = result.stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        actual = _metadata_head(path)
        if actual is None:
            raise ExternalBaselineBlocked(
                f"cannot read git revision for {path}: {error}"
            ) from error
    if actual != expected:
        raise ExternalBaselineBlocked(
            f"source revision mismatch for {path}: required {expected}, found {actual}"
        )
    return actual


def matlab_literal(path: str | Path) -> str:
    """Quote a validated path for a MATLAB single-quoted character vector."""
    return str(Path(path).resolve()).replace("'", "''")
