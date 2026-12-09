"""Machine-enforced protocol gate for Adult and COMPAS experiments."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from surface.baselines.source_lock import ExternalBaselineBlocked, require_git_revision

SUPPORTED = {"adult", "compas"}
REQUIRED_FIELDS = (
    "dataset.source_url", "dataset.revision", "dataset.path", "dataset.sha256",
    "split.strategy", "split.seed", "split.train_fraction",
    "task.label", "task.protected_attribute", "task.favorable_label",
    "task.privileged_group", "preprocessing.missing_values",
    "preprocessing.categorical_encoding", "preprocessing.numeric_scaling",
    "model.architecture", "model.activation", "model.regularization",
    "objectives.prediction_loss", "objectives.fairness_surrogate",
    "objectives.orientation", "optimizer.implementation", "optimizer.revision",
    "optimizer.steps", "optimizer.learning_rate", "scalarization.kind",
    "scalarization.reference_point", "evaluation.metrics",
    "evaluation.seeds", "evaluation.bootstrap_samples",
)


def _value(config: Mapping[str, Any], dotted: str) -> Any:
    current: Any = config
    for key in dotted.split("."):
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or value.strip().lower() in {"todo", "tbd", "unfrozen"}
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_fairness_protocol(config: Mapping[str, Any], *, root: str | Path = ".") -> dict[str, Any]:
    benchmark = str(config.get("benchmark", "")).lower()
    if benchmark not in SUPPORTED:
        raise ValueError(f"fairness benchmark must be one of {sorted(SUPPORTED)}")
    missing = [field for field in REQUIRED_FIELDS if _missing(_value(config, field))]
    root = Path(root).resolve()
    raw_path = _value(config, "dataset.path")
    dataset_path = None
    dataset_exists = False
    actual_sha256 = None
    hash_matches = False
    if not _missing(raw_path):
        dataset_path = Path(str(raw_path))
        dataset_path = dataset_path if dataset_path.is_absolute() else root / dataset_path
        dataset_exists = dataset_path.is_file()
        if dataset_exists:
            actual_sha256 = sha256_file(dataset_path)
            expected = str(_value(config, "dataset.sha256") or "").lower()
            hash_matches = actual_sha256 == expected
    issues = []
    raw_source_root = _value(config, "dataset.source_root")
    source_root = None
    source_revision_matches = None
    actual_source_revision = None
    if not _missing(raw_source_root):
        source_root = Path(str(raw_source_root))
        source_root = source_root if source_root.is_absolute() else root / source_root
        try:
            actual_source_revision = require_git_revision(
                source_root, str(_value(config, "dataset.revision")),
            )
            source_revision_matches = True
        except ExternalBaselineBlocked as error:
            source_revision_matches = False
            issues.append(str(error))
    if missing:
        issues.append("required protocol fields are unfrozen")
    if not dataset_exists:
        issues.append("dataset snapshot is absent")
    elif not hash_matches:
        issues.append("dataset SHA-256 differs from the frozen protocol")
    seeds = _value(config, "evaluation.seeds")
    if isinstance(seeds, list) and (len(seeds) < 5 or len(set(seeds)) != len(seeds)):
        issues.append("evaluation requires at least five distinct seeds")
    return {
        "schema_version": "surface-fairness-protocol-audit-v1",
        "benchmark": benchmark,
        "status": "approved" if not issues else "blocked",
        "missing_fields": missing,
        "issues": issues,
        "dataset_path": None if dataset_path is None else str(dataset_path),
        "dataset_exists": dataset_exists,
        "expected_sha256": _value(config, "dataset.sha256"),
        "actual_sha256": actual_sha256,
        "dataset_hash_matches": hash_matches,
        "source_root": None if source_root is None else str(source_root),
        "expected_source_revision": _value(config, "dataset.revision"),
        "actual_source_revision": actual_source_revision,
        "source_revision_matches": source_revision_matches,
        "note": "Approval freezes a runnable protocol; it does not establish a regular PF chart.",
    }
