"""Evaluation helpers: ranking quality, calibration, lift and cost curves.

Model selection here is not "highest AUC wins". The operating choice is driven
by expected review cost, and the reported metrics always include a calibration
check because a risk score that is not calibrated cannot be turned into a
defensible scorecard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    pred = (proba >= threshold).astype(int)
    return {
        "n": float(len(y_true)),
        "base_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6))),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "flagged_rate": float(pred.mean()),
        "threshold": float(threshold),
    }


def calibration_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs. observed breach rate per probability decile."""

    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    frame["bin"] = pd.qcut(frame["p"], q=n_bins, duplicates="drop")
    table = (
        frame.groupby("bin", observed=True)
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        .reset_index(drop=True)
    )
    table["gap"] = table["mean_predicted"] - table["observed_rate"]
    table.attrs["ece"] = float(
        (table["gap"].abs() * table["n"]).sum() / max(1, table["n"].sum())
    )
    return table


def lift_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Cumulative capture by score decile — the language planners already use."""

    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    frame = frame.sort_values("p", ascending=False).reset_index(drop=True)
    frame["decile"] = np.minimum((np.arange(len(frame)) * n_bins // len(frame)) + 1, n_bins)
    frame["cum_breaches"] = frame["y"].cumsum()
    total = max(1, int(frame["y"].sum()))

    table = (
        frame.groupby("decile")
        .agg(n=("y", "size"), breaches=("y", "sum"), mean_score=("p", "mean"))
        .reset_index()
    )
    table["breach_rate"] = table["breaches"] / table["n"]
    table["lift"] = table["breach_rate"] / max(frame["y"].mean(), 1e-9)
    table["cumulative_capture"] = table["breaches"].cumsum() / total
    return table


def bootstrap_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    metric,
    n_boot: int = 400,
    random_state: int = 7,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile interval for a ranking metric; rows are the resampling unit."""

    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rng = np.random.default_rng(random_state)
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        values.append(metric(yb, proba[idx]))
    if not values:
        return (float("nan"), float("nan"))
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def cost_curve(
    y_true: np.ndarray,
    proba: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    n_points: int = 120,
) -> pd.DataFrame:
    """Average cost per scored activity across candidate thresholds."""

    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba)
    grid = np.unique(np.quantile(proba, np.linspace(0.01, 0.99, n_points)))
    rows = []
    for t in grid:
        pred = (proba >= t).astype(int)
        fn = int(((pred == 0) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        rows.append(
            {
                "threshold": float(t),
                "flagged_rate": float(pred.mean()),
                "false_negatives": fn,
                "false_positives": fp,
                "avg_cost": (fn * cost_fn + fp * cost_fp) / max(1, len(y_true)),
                "recall": float((y_true & pred).sum() / max(1, y_true.sum())),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    cost_fn: float,
    cost_fp: float,
    min_recall: float = 0.5,
    max_review_rate: float = 1.0,
) -> tuple[float, pd.DataFrame]:
    """Pick the threshold that minimizes expected review cost.

    ``min_recall`` keeps the search from drifting to a useless "flag nobody"
    corner when false positives are cheap in the cost matrix but expensive in
    trust. Ties break toward the lower threshold.
    """

    curve = cost_curve(y_true, proba, cost_fn, cost_fp)
    usable = curve[(curve["recall"] >= min_recall) & (curve["flagged_rate"] <= max_review_rate)]
    if usable.empty:
        usable = curve[curve["flagged_rate"] <= max_review_rate]
    if usable.empty:
        usable = curve
    best = usable.sort_values(["avg_cost", "threshold"]).iloc[0]
    return float(best["threshold"]), curve


def subgroup_metrics(
    frame: pd.DataFrame,
    proba: np.ndarray,
    target: str,
    columns: tuple[str, ...] = ("discipline", "phase"),
    min_rows: int = 40,
) -> pd.DataFrame:
    """Ranking and calibration quality per subgroup.

    Small groups are reported with their row count and a NaN AUC rather than a
    flattering number fitted to a dozen rows.
    """

    data = frame.copy()
    data["_p"] = np.asarray(proba)
    rows = []
    for column in columns:
        for value, group in data.groupby(column, observed=True):
            y = group[target].to_numpy()
            if len(group) < min_rows or y.min() == y.max():
                rows.append(
                    {
                        "dimension": column,
                        "group": str(value),
                        "rows": len(group),
                        "base_rate": float(y.mean()),
                        "mean_predicted": float(group["_p"].mean()),
                        "roc_auc": float("nan"),
                        "pr_auc": float("nan"),
                    }
                )
                continue
            rows.append(
                {
                    "dimension": column,
                    "group": str(value),
                    "rows": len(group),
                    "base_rate": float(y.mean()),
                    "mean_predicted": float(group["_p"].mean()),
                    "roc_auc": float(roc_auc_score(y, group["_p"])),
                    "pr_auc": float(average_precision_score(y, group["_p"])),
                }
            )
    return pd.DataFrame(rows)


def heuristic_reference(frame: pd.DataFrame) -> np.ndarray:
    """A planner-style weighted rank, used as an honest non-ML benchmark.

    It sees the same columns a scheduler would eyeball (gap, variance, material
    shortfall, late procurement) with hand-set weights, no fitting.
    """

    # Fixed scales, no ranks: a rank would quietly use the whole scoring window
    # to build its own benchmark.
    components = [
        frame["progress_gap_pct"].clip(0, 60) / 60,
        frame["schedule_variance_days"].clip(0, 60) / 60,
        frame["material_shortfall_pct"].clip(0, 80) / 80,
        frame["procurement_late_days"].clip(0, 45) / 45,
    ]
    weights = np.array([0.40, 0.30, 0.20, 0.10])
    return (np.column_stack([c.to_numpy() for c in components]) @ weights).ravel()
