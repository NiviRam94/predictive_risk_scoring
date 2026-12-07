"""Model definitions: a transparent baseline, a constrained gradient booster,
and isotonic calibration fitted on a holdout carved from the training period.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ModelingConfig
from .features import CATEGORICAL_FEATURES


def _split_columns(feature_cols: list[str]) -> tuple[list[str], list[str]]:
    cats = [c for c in feature_cols if c in CATEGORICAL_FEATURES]
    nums = [c for c in feature_cols if c not in cats]
    return cats, nums


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    cats, nums = _split_columns(feature_cols)
    return ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
            ("numeric", "passthrough", nums),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_logistic(feature_cols: list[str], config: ModelingConfig) -> Pipeline:
    """Interpretable baseline: linear in log-odds, no interactions."""

    return Pipeline(
        [
            ("prepare", build_preprocessor(feature_cols)),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.35,
                    max_iter=4000,
                    solver="lbfgs",
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def build_gradient_boosting(feature_cols: list[str], config: ModelingConfig) -> Pipeline:
    """Non-linear challenger with monotonic constraints on the obvious drivers."""

    pipe = Pipeline(
        [
            ("prepare", build_preprocessor(feature_cols)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.03,
                    max_iter=400,
                    max_leaf_nodes=12,
                    min_samples_leaf=40,
                    l2_regularization=3.0,
                    early_stopping=False,
                    random_state=config.random_state,
                ),
            ),
        ]
    )
    return pipe


def apply_monotonic_constraints(
    pipeline: Pipeline, feature_cols: list[str], config: ModelingConfig
) -> None:
    """Translate domain direction hints into HGB monotonic constraints.

    Called after the preprocessor has been fitted, because one-hot expansion
    changes the column order. Constraints only apply to the numeric block, so
    categorical effects stay free to point either way.
    """

    prep: ColumnTransformer = pipeline.named_steps["prepare"]
    names = list(prep.get_feature_names_out())
    cats = set(CATEGORICAL_FEATURES)
    constraints = [
        1 if (name in config.monotonic_increases and name not in cats) else 0
        for name in names
    ]
    pipeline.named_steps["model"].set_params(monotonic_cst=constraints)


@dataclass
class RiskModel:
    """A fitted pipeline plus an optional probability calibrator."""

    name: str
    pipeline: Pipeline
    calibrator: LogisticRegression | IsotonicRegression | None = None
    calibration_method: str = "none"
    feature_names: list[str] = field(default_factory=list)
    threshold: float = 0.5

    #: Probabilities are clipped below 1 so a scorecard never reports certainty.
    prob_ceiling: float = 0.95
    prob_floor: float = 0.002

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.raw_score(X)
        if self.calibrator is None:
            return np.clip(p, self.prob_floor, self.prob_ceiling)
        if self.calibration_method == "sigmoid":
            p = self.calibrator.predict_proba(np.asarray(p).reshape(-1, 1))[:, 1]
        else:
            p = self.calibrator.predict(np.clip(p, 1e-6, 1 - 1e-6))
        return np.clip(p, self.prob_floor, self.prob_ceiling)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


def refit_with_monotonic_constraints(
    pipeline: Pipeline,
    feature_cols: list[str],
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    config: ModelingConfig,
) -> None:
    """Refit the booster after translating domain monotonicity hints.

    The preprocessor has to be fitted first, because one-hot expansion defines
    the constraint vector's length. The preprocessor is then reused as-is.
    """

    apply_monotonic_constraints(pipeline, feature_cols, config)
    prepared = pipeline.named_steps["prepare"].transform(X_fit)
    pipeline.named_steps["model"].fit(prepared, y_fit)


def fit_with_calibration(
    pipeline: Pipeline,
    name: str,
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    config: ModelingConfig,
    feature_cols: list[str] | None = None,
    monotonic: bool = False,
) -> RiskModel:
    """Fit the base model, then calibrate its probabilities on held-out data.

    Isotonic regression is used only when the calibration slice is large enough
    and contains both classes; otherwise the model keeps its native
    probabilities and the run summary flags the fallback.
    """

    pipeline.fit(X_fit, y_fit)
    if monotonic and feature_cols is not None:
        refit_with_monotonic_constraints(pipeline, feature_cols, X_fit, y_fit, config)

    calibrator = None
    method = "none"
    if len(y_cal) >= 150 and len(np.unique(y_cal)) == 2:
        raw = pipeline.predict_proba(X_cal)[:, 1]
        if config.calibration_method == "isotonic":
            calibrator = IsotonicRegression(
                y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
            ).fit(raw, y_cal)
        else:
            calibrator = LogisticRegression(C=1e6, solver="lbfgs").fit(
                raw.reshape(-1, 1), y_cal
            )
        method = config.calibration_method

    model = RiskModel(
        name=name, pipeline=pipeline, calibrator=calibrator, calibration_method=method
    )
    model.feature_names = list(pipeline.named_steps["prepare"].get_feature_names_out())
    return model
