"""Turn probabilities into something a planning meeting can act on.

Calibrated probability -> points score (PDO scaling) -> risk band -> reason
codes. The scorecard is monotone in probability by construction, so a higher
score always means lower risk and nobody has to reverse-engineer the mapping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ModelingConfig

#: Human-readable names used in reason codes and reports.
FEATURE_LABELS = {
    "progress_gap_pct": "progress behind plan",
    "schedule_variance_days": "schedule variance",
    "material_readiness_pct": "material readiness",
    "material_shortfall_pct": "material shortfall",
    "procurement_late_days": "late procurement",
    "procurement_pressure": "procurement pressure",
    "crew_fill_rate": "crew fill rate",
    "resource_gap": "crew shortfall",
    "rework_hours_30d": "rework hours",
    "rework_intensity": "rework per crew member",
    "open_change_orders": "open change orders",
    "change_pressure": "change orders vs contract value",
    "open_rfis": "open RFIs",
    "rfi_density": "RFIs per crew member",
    "supplier_risk": "supplier unreliability",
    "supplier_otif_pct": "supplier on-time rate",
    "critical_path": "critical-path activity",
    "days_to_milestone": "days to milestone",
    "progress_velocity_30d": "recent progress velocity",
    "variance_trend": "worsening schedule variance",
    "log_change_orders": "open change orders (log)",
    "log_rework_hours": "rework hours (log)",
    "log_rfis": "open RFIs (log)",
    "planned_pct_complete": "lifecycle position",
    "actual_pct_complete": "actual progress",
    "contract_value_musd": "contract value",
    "crew_size": "crew size",
}


def probability_to_score(proba: np.ndarray, config: ModelingConfig) -> np.ndarray:
    """PDO scorecard points: higher score = lower risk."""

    p = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    factor = config.scorecard_points_to_double / np.log(2.0)
    offset = config.scorecard_base_score - factor * np.log(config.scorecard_base_odds)
    odds_good = (1.0 - p) / p
    raw = np.round(offset + factor * np.log(odds_good))
    return np.clip(raw, config.scorecard_min, config.scorecard_max).astype(int)


def assign_bands(proba: np.ndarray, config: ModelingConfig) -> pd.Series:
    """Cut calibrated probabilities into the review bands."""

    cuts = [-0.01, *config.band_cuts, 1.01]
    return pd.cut(
        np.asarray(proba),
        bins=cuts,
        labels=list(config.band_labels),
        include_lowest=True,
    ).astype(str)


def reason_codes(
    contributions: pd.DataFrame | None,
    k: int = 3,
    min_share: float = 0.08,
) -> list[str]:
    """Top positive risk drivers per row, phrased for a review note.

    ``contributions`` must hold one row per scored record, aligned by position,
    with one column per raw feature (positive = pushed risk up).
    """

    if contributions is None or contributions.empty:
        return []

    values = contributions.to_numpy()
    columns = list(contributions.columns)
    out: list[str] = []
    for row in values:
        positive = np.clip(row, 0, None)
        total = positive.sum()
        if total <= 0:
            out.append("no material driver above threshold")
            continue
        order = np.argsort(positive)[::-1][:k]
        picks = [
            f"{FEATURE_LABELS.get(columns[i], columns[i])} ({positive[i] / total:.0%})"
            for i in order
            if positive[i] / total >= min_share
        ]
        out.append("; ".join(picks) if picks else "no material driver above threshold")
    return out


def score_frame(
    frame: pd.DataFrame,
    proba: np.ndarray,
    config: ModelingConfig,
    threshold: float,
    contributions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach probability, score, band and reason codes to the source rows."""

    scored = frame.copy()
    scored["risk_probability"] = np.round(np.asarray(proba), 4)
    scored["risk_score"] = probability_to_score(proba, config)
    scored["risk_band"] = assign_bands(proba, config)
    scored["flagged"] = (np.asarray(proba) >= threshold).astype(int)
    if contributions is not None and len(contributions) == len(scored):
        scored["reason_codes"] = reason_codes(contributions)
    else:
        scored["reason_codes"] = ""
    return scored


def project_summary(
    scored: pd.DataFrame, config: ModelingConfig, threshold: float | None = None
) -> pd.DataFrame:
    """Portfolio view: where the risk actually sits."""

    frame = scored.copy()
    review_threshold = config.band_cuts[2] if threshold is None else threshold
    frame["above_review_threshold"] = (
        frame["risk_probability"] >= review_threshold
    ).astype(int)

    summary = (
        frame.groupby("project_id")
        .agg(
            activities=("activity_id", "nunique"),
            observations=("activity_id", "size"),
            mean_score=("risk_score", "mean"),
            mean_probability=("risk_probability", "mean"),
            expected_breaches=("risk_probability", "sum"),
            high_risk_rows=("above_review_threshold", "sum"),
            severe_rows=("risk_band", lambda s: int((s == config.band_labels[-1]).sum())),
        )
        .reset_index()
    )
    summary["mean_score"] = summary["mean_score"].round(1)
    summary["mean_probability"] = summary["mean_probability"].round(3)
    summary["expected_breaches"] = summary["expected_breaches"].round(2)
    return summary.sort_values("mean_probability", ascending=False).reset_index(drop=True)


def band_summary(scored: pd.DataFrame, config: ModelingConfig) -> pd.DataFrame:
    """Row counts, mean score and observed breach rate per band."""

    frame = scored.copy()
    table = (
        frame.groupby("risk_band", observed=True)
        .agg(
            rows=("risk_probability", "size"),
            mean_probability=("risk_probability", "mean"),
            mean_score=("risk_score", "mean"),
            observed_breach_rate=(config.target, "mean"),
        )
        .reindex(list(config.band_labels))
        .dropna(how="all")
        .reset_index()
    )
    table["mean_probability"] = table["mean_probability"].round(3)
    table["mean_score"] = table["mean_score"].round(1)
    table["observed_breach_rate"] = table["observed_breach_rate"].round(3)
    return table
