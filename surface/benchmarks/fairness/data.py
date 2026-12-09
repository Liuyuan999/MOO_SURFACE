"""Protocol-driven tabular loading for Adult and COMPAS fairness tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class FairnessData:
    """Frozen train/validation/test arrays and their preprocessing provenance."""

    train_features: Array
    train_labels: Array
    train_protected: Array
    validation_features: Array
    validation_labels: Array
    validation_protected: Array
    test_features: Array
    test_labels: Array
    test_protected: Array
    feature_names: tuple[str, ...]
    metadata: dict[str, Any]

    @property
    def input_dimension(self) -> int:
        return int(self.train_features.shape[1])


def _mapping_value(mapping: Mapping[Any, Any], value: Any) -> Any:
    if value in mapping:
        return mapping[value]
    text = str(value)
    if text in mapping:
        return mapping[text]
    return value


def _apply_filters(frame, filters: list[Mapping[str, Any]]):
    for item in filters:
        column = str(item["column"])
        operation = str(item["op"]).lower()
        value = item.get("value")
        if column not in frame:
            raise ValueError(f"filter column {column!r} is absent")
        series = frame[column]
        if operation == "eq":
            keep = series == value
        elif operation == "ne":
            keep = series != value
        elif operation == "in":
            keep = series.isin(list(value))
        elif operation == "not_in":
            keep = ~series.isin(list(value))
        elif operation == "between":
            lower, upper = value
            keep = series.between(lower, upper, inclusive="both")
        else:
            raise ValueError(f"unsupported dataset filter operation {operation!r}")
        frame = frame.loc[keep].copy()
    return frame


def _apply_derived_features(frame, specifications: list[Mapping[str, Any]]):
    """Apply only explicitly registered deterministic feature derivations."""
    import pandas as pd

    for item in specifications:
        kind = str(item["kind"]).lower()
        output = str(item["output"])
        if kind != "datetime_difference_days":
            raise ValueError(f"unsupported derived feature kind {kind!r}")
        start, end = str(item["start"]), str(item["end"])
        if start not in frame or end not in frame:
            raise ValueError(f"derived datetime columns {start!r}, {end!r} are absent")
        start_values = pd.to_datetime(
            frame[start], format=item.get("format"), errors="raise",
        )
        end_values = pd.to_datetime(
            frame[end], format=item.get("format"), errors="raise",
        )
        frame[output] = (end_values - start_values).dt.days
    return frame


def _split_indices(labels: Array, protected: Array, split: Mapping[str, Any]) -> tuple[Array, Array, Array]:
    strategy = str(split["strategy"]).lower()
    seed = int(split["seed"])
    train_fraction = float(split["train_fraction"])
    validation_fraction = float(split.get("validation_fraction", 0.0))
    if train_fraction <= 0.0 or validation_fraction < 0.0 or train_fraction + validation_fraction >= 1.0:
        raise ValueError("split fractions must leave nonempty train and test proportions")
    if strategy == "sklearn_random_70_10_20_v1":
        # Match sklearn ShuffleSplit/train_test_split without requiring
        # sklearn at runtime. LibMOON initializes RandomState(seed) afresh for
        # each of its two sequential splits.
        def split_once(indices: Array, test_fraction: float) -> tuple[Array, Array]:
            n_test = int(np.ceil(test_fraction * len(indices)))
            if n_test < 1 or n_test >= len(indices):
                raise ValueError("sklearn-compatible split produced an invalid test size")
            permutation = np.random.RandomState(seed).permutation(len(indices))
            test_indices = indices[permutation[:n_test]]
            train_indices = indices[permutation[n_test:]]
            return train_indices, test_indices

        indices = np.arange(len(labels))
        train_validation, test = split_once(
            indices, 1.0 - train_fraction - validation_fraction,
        )
        train, validation = split_once(
            train_validation,
            round(validation_fraction / (train_fraction + validation_fraction), 15),
        )
        return np.asarray(train), np.asarray(validation), np.asarray(test)
    if strategy in {"joint_stratified", "numpy_joint_stratified_v1"}:
        strata = np.column_stack((labels, protected))
        _, group = np.unique(strata, axis=0, return_inverse=True)
    elif strategy in {"label_stratified", "stratified"}:
        _, group = np.unique(labels, return_inverse=True)
    elif strategy in {"random", "numpy_random_v1"}:
        group = np.zeros(len(labels), dtype=int)
    else:
        raise ValueError(f"unsupported split strategy {strategy!r}")
    rng = np.random.default_rng(seed)
    train_parts, validation_parts, test_parts = [], [], []
    for value in np.unique(group):
        indices = np.flatnonzero(group == value)
        rng.shuffle(indices)
        train_end = int(np.floor(train_fraction * len(indices)))
        validation_end = train_end + int(np.floor(validation_fraction * len(indices)))
        if len(indices) >= 2:
            train_end = min(max(train_end, 1), len(indices) - 1)
            validation_end = max(validation_end, train_end)
        train_parts.append(indices[:train_end])
        validation_parts.append(indices[train_end:validation_end])
        test_parts.append(indices[validation_end:])
    outputs = []
    for parts in (train_parts, validation_parts, test_parts):
        indices = np.concatenate(parts) if parts else np.empty(0, dtype=int)
        rng.shuffle(indices)
        outputs.append(indices)
    train, validation, test = outputs
    if len(train) == 0 or len(test) == 0:
        raise ValueError("frozen split produced an empty train or test set")
    return train, validation, test


def load_fairness_data(config: Mapping[str, Any], *, root: str | Path = ".") -> FairnessData:
    """Load only an explicitly frozen, hashed fairness protocol.

    The protocol audit is intentionally separate. This loader never downloads
    data and never guesses a label, protected attribute, filter, or replacement.
    """
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("fairness loading requires pandas") from error

    root = Path(root).resolve()
    dataset = config["dataset"]
    path = Path(str(dataset["path"]))
    path = path if path.is_absolute() else root / path
    frame = pd.read_csv(path)
    original_rows = len(frame)
    frame = _apply_filters(frame, list(dataset.get("filters", [])))

    preprocessing = config["preprocessing"]
    frame = _apply_derived_features(
        frame, list(preprocessing.get("derived_features", [])),
    )
    for column, replacements in dict(preprocessing.get("replacements", {})).items():
        if column not in frame:
            raise ValueError(f"replacement column {column!r} is absent")
        frame[column] = frame[column].replace(dict(replacements))
    missing = str(preprocessing["missing_values"]).lower()
    frame = frame.replace(list(preprocessing.get("missing_tokens", [])), np.nan)
    if missing == "drop_rows":
        frame = frame.dropna().copy()
    elif missing == "reject":
        pass
    else:
        raise ValueError("missing_values must be reject or drop_rows")

    task = config["task"]
    label_column = str(task["label"])
    protected_column = str(task["protected_attribute"])
    if label_column not in frame or protected_column not in frame:
        raise ValueError("frozen label or protected-attribute column is absent")
    label_mapping = dict(task.get("label_mapping", {}))
    protected_mapping = dict(task.get("protected_mapping", {}))
    raw_labels = frame[label_column].map(lambda value: _mapping_value(label_mapping, value))
    raw_protected = frame[protected_column].map(lambda value: _mapping_value(protected_mapping, value))
    favorable = task["favorable_label"]
    privileged = task["privileged_group"]
    labels = (raw_labels.to_numpy() == favorable).astype(np.float32)
    protected = (raw_protected.to_numpy() == privileged).astype(np.int64)
    if len(np.unique(labels)) != 2 or len(np.unique(protected)) != 2:
        raise ValueError("label and protected attribute must both contain two frozen groups")

    drop_columns = {label_column, protected_column, *map(str, preprocessing.get("drop_columns", []))}
    selected = preprocessing.get("feature_columns")
    if selected is None:
        feature_frame = frame.drop(columns=list(drop_columns), errors="ignore")
    else:
        selected = [str(value) for value in selected]
        absent = sorted(set(selected) - set(frame.columns))
        if absent:
            raise ValueError(f"frozen feature columns are absent: {absent}")
        feature_frame = frame[selected].copy()
    if missing == "reject" and (
        feature_frame.isna().any().any()
        or frame[[label_column, protected_column]].isna().any().any()
    ):
        raise ValueError("selected protocol columns contain missing values")
    encoding = str(preprocessing["categorical_encoding"]).lower()
    if encoding not in {"one_hot", "one_hot_global_categories"}:
        raise ValueError("categorical_encoding must be one_hot or one_hot_global_categories")
    feature_frame = pd.get_dummies(feature_frame, drop_first=False, dtype=float)
    features = feature_frame.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(features)):
        raise ValueError("preprocessed feature matrix is not finite")

    train, validation, test = _split_indices(labels, protected, config["split"])
    scaling = str(preprocessing["numeric_scaling"]).lower()
    if scaling == "train_zscore":
        mean = features[train].mean(axis=0)
        scale = features[train].std(axis=0)
    elif scaling == "global_zscore":
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
    elif scaling == "none":
        mean = np.zeros(features.shape[1])
        scale = np.ones(features.shape[1])
    else:
        raise ValueError("numeric_scaling must be train_zscore, global_zscore, or none")
    scale = np.where(scale > 0.0, scale, 1.0)
    features = ((features - mean) / scale).astype(np.float32)

    def arrays(indices: Array) -> tuple[Array, Array, Array]:
        return features[indices], labels[indices], protected[indices]

    train_arrays = arrays(train)
    validation_arrays = arrays(validation)
    test_arrays = arrays(test)
    return FairnessData(
        *train_arrays, *validation_arrays, *test_arrays,
        feature_names=tuple(map(str, feature_frame.columns)),
        metadata={
            "source_rows": int(original_rows),
            "filtered_rows": int(len(frame)),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "input_dimension": int(features.shape[1]),
            "split_strategy": str(config["split"]["strategy"]),
            "split_seed": int(config["split"]["seed"]),
            "categorical_encoding": encoding,
            "numeric_scaling": scaling,
            "feature_names": list(map(str, feature_frame.columns)),
        },
    )
