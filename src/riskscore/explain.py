"""Local and global explanations.

Reason codes are only useful if they point at inputs a planner controls, so
one-hot expansions are folded back to their parent feature before anything is
reported. The booster uses SHAP values; the linear baseline falls back to
coefficient-times-value contributions, which are exact for that model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES
from .models import RiskModel


def _base_feature(name: str) -> str:
    for cat in CATEGORICAL_FEATURES:
        if name.startswith(f"{cat}_"):
            return cat
    return name


def _transformed(model: RiskModel, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    prep = model.pipeline.named_steps["prepare"]
    names = list(model.feature_names) or list(prep.get_feature_names_out())
    values = prep.transform(X)
    return pd.DataFrame(np.asarray(values), columns=names, index=X.index), names


def shap_contributions(model: RiskModel, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row contribution of each raw feature to the risk log-odds."""

    transformed, names = _transformed(model, X)
    estimator = model.pipeline.named_steps["model"]

    if estimator.__class__.__name__ == "HistGradientBoostingClassifier":
        import shap  # imported lazily so the core pipeline has no hard dependency

        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(transformed.to_numpy())
        if isinstance(values, list):  # some versions return [class0, class1]
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, -1]
        contributions = pd.DataFrame(values, columns=names, index=X.index)
    else:
        coef = estimator.coef_.ravel()
        contributions = transformed.mul(coef, axis=1)

    folded = contributions.T.groupby([_base_feature(n) for n in names]).sum().T
    return folded


def global_importance(contributions: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Mean absolute contribution, normalized to a share of total movement."""

    importance = contributions.abs().mean().sort_values(ascending=False)
    share = importance / max(importance.sum(), 1e-9)
    table = pd.DataFrame(
        {"feature": importance.index, "mean_abs_contribution": importance.to_numpy(), "share": share.to_numpy()}
    ).head(top_n)
    table["mean_abs_contribution"] = table["mean_abs_contribution"].round(4)
    table["share"] = table["share"].round(3)
    return table.reset_index(drop=True)
