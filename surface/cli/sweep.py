"""Sweep entry-point compatibility wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .run import sweep_n


def run_sweep(config: dict[str, Any]) -> Path:
    """Run the implemented legacy M=2 resolution sweep."""
    return sweep_n(config)
