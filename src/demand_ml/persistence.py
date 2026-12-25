"""Model serialization: save, load, and predict with sklearn estimators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from demand_ml.features import FEATURE_COLUMNS


def save_model(model: Any, filepath: str | Path) -> None:
    """Serialize model to disk using joblib; creates parent directories."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(filepath: str | Path) -> Any:
    """Deserialize sklearn model from joblib file."""
    return joblib.load(filepath)


def save_feature_bounds(bounds: dict[str, tuple[float, float]], filepath: str | Path) -> None:
    """Serialize feature (min, max) bounds to JSON; creates parent directories."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(bounds, f)


def load_feature_bounds(filepath: str | Path) -> dict[str, tuple[float, float]]:
    """Deserialize feature (min, max) bounds from JSON file."""
    path = Path(filepath)
    with open(path) as f:
        raw = json.load(f)
    return {k: tuple(v) for k, v in raw.items()}


def save_model_metadata(metadata: dict[str, Any], filepath: str | Path) -> None:
    """Serialize model metadata (training date, feature names, etc.) to JSON."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def load_model_metadata(filepath: str | Path) -> dict[str, Any]:
    """Deserialize model metadata from JSON file."""
    path = Path(filepath)
    if not path.exists():
        return {}
    with open(path) as f:
        return dict(json.load(f))


def predict(
    model: Any | str | Path, features: pd.DataFrame, *, use_feature_subset: bool = True
) -> pd.Series:
    """Generate demand predictions from model and features DataFrame.

    If model is str/Path, loads it first. If use_feature_subset=True, keeps only FEATURE_COLUMNS.
    """
    if isinstance(model, (str, Path)):
        model = load_model(model)

    if use_feature_subset:
        features = features[FEATURE_COLUMNS]

    return pd.Series(model.predict(features), index=features.index)
