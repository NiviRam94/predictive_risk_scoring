"""Persist and reload a fitted scoring bundle.

The bundle is deliberately explicit: model, feature order, config and operating
threshold travel together so a scorer can never silently mismatch the training
frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from .config import Config
from .features import build_features, validate_raw
from .models import RiskModel
from .scoring import score_frame


@dataclass
class ScoringBundle:
    model: RiskModel
    features: list[str]
    config: Config
    threshold: float
    trained_at: str


def save_bundle(bundle: ScoringBundle, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path) -> ScoringBundle:
    return joblib.load(Path(path))


def score_new_frame(bundle: ScoringBundle, frame: pd.DataFrame) -> pd.DataFrame:
    """Score an unlabelled snapshot extract with a saved bundle."""

    clean = validate_raw(frame, require_target=False)
    engineered = build_features(clean, bundle.config.modeling)
    missing = [c for c in bundle.features if c not in engineered.columns]
    if missing:
        raise ValueError(f"Scoring data is missing model features: {missing}")

    X = engineered[bundle.features]
    proba = bundle.model.predict_proba(X)
    from .explain import shap_contributions

    contributions = shap_contributions(bundle.model, X)
    return score_frame(
        engineered, proba, bundle.config.modeling, bundle.threshold, contributions
    )
