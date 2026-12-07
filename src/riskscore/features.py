"""Feature engineering and leakage guards.

Two rules drive this module:

1. Every feature must be knowable on the snapshot date. Anything that depends
   on the label window is excluded and asserted against.
2. Derived features encode planner reasoning (progress gap, material
   shortfall, crew gap) rather than raw columns alone, because reviewers need
   to recognize the signal in the scorecard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ModelingConfig

CATEGORICAL_FEATURES = ("discipline", "phase")

#: Curated predictor set. Every entry earns its place: a planner can explain it,
#: it is knowable at snapshot time, and it is not a near-duplicate of another
#: column. The ``wide`` option in ``ModelingConfig`` exposes everything above.
CORE_FEATURES = (
    "discipline",
    "phase",
    "critical_path",
    "planned_pct_complete",
    "actual_pct_complete",
    "progress_gap_pct",
    "schedule_variance_days",
    "material_shortfall_pct",
    "procurement_late_days",
    "crew_fill_rate",
    "resource_gap",
    "rework_intensity",
    "open_change_orders",
    "open_rfis",
    "days_to_milestone",
    "progress_velocity_30d",
    "variance_trend",
)

#: Raw extract columns that become model features eventually.
REQUIRED_COLUMNS = (
    "project_id",
    "activity_id",
    "snapshot_date",
    "planned_finish_date",
    "discipline",
    "phase",
    "critical_path",
    "contract_value_musd",
    "planned_pct_complete",
    "actual_pct_complete",
    "schedule_variance_days",
    "material_readiness_pct",
    "procurement_late_days",
    "crew_fill_rate",
    "rework_hours_30d",
    "open_change_orders",
    "open_rfis",
    "supplier_otif_pct",
    "crew_size",
    "breach_next_30d",
)

#: Columns that would leak the answer or the future. The feature builder refuses
#: to model with any of these present as predictors.
FORBIDDEN_PREDICTORS = (
    "breach_next_30d",
    "actual_breach_date",
    "outcome",
    "closed_after_breach",
)


class LeakageError(ValueError):
    """Raised when a forbidden or future-dated column would enter the model."""


def validate_raw(frame: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Check schema, ranges and uniqueness before any modelling happens.

    ``require_target=False`` supports scoring an unlabelled as-of extract with a
    saved bundle.
    """

    required = REQUIRED_COLUMNS if require_target else tuple(
        c for c in REQUIRED_COLUMNS if c != "breach_next_30d"
    )
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = frame.copy()
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"]).dt.normalize()
    out["planned_finish_date"] = pd.to_datetime(out["planned_finish_date"]).dt.normalize()

    if out[["project_id", "activity_id", "snapshot_date"]].isna().any().any():
        raise ValueError("Identifiers and snapshot_date must be non-null")
    if require_target and not set(out["breach_next_30d"].unique()).issubset({0, 1}):
        raise ValueError("breach_next_30d must be binary")
    if out["snapshot_date"].duplicated().all():
        raise ValueError("All snapshot dates identical; cannot build a time split")

    pct_cols = ["planned_pct_complete", "actual_pct_complete", "material_readiness_pct", "supplier_otif_pct"]
    for col in pct_cols:
        if out[col].lt(0).any() or out[col].gt(100).any():
            raise ValueError(f"{col} outside 0-100")

    dupes = out.duplicated(["activity_id", "snapshot_date"])
    if dupes.any():
        raise ValueError(f"{int(dupes.sum())} duplicate activity/snapshot rows")

    # A milestone can never precede the snapshot it is scored at.
    if (out["planned_finish_date"] < out["snapshot_date"] - pd.Timedelta(days=30)).any():
        raise ValueError("planned_finish_date far before snapshot_date; check date parsing")

    return out.sort_values(["snapshot_date", "project_id", "activity_id"]).reset_index(drop=True)


def build_features(frame: pd.DataFrame, config: ModelingConfig | None = None) -> pd.DataFrame:
    """Return the modelling frame: features plus target and identifiers."""

    cfg = config or ModelingConfig()
    df = frame.copy()

    leaked = [c for c in df.columns if c in FORBIDDEN_PREDICTORS and c != cfg.target]
    if leaked:
        raise LeakageError(f"Leakage columns present in feature frame: {leaked}")

    df["days_to_milestone"] = (df["planned_finish_date"] - df["snapshot_date"]).dt.days.clip(lower=0)
    df["progress_gap_pct"] = (df["planned_pct_complete"] - df["actual_pct_complete"]).clip(lower=0)
    df["material_shortfall_pct"] = 100.0 - df["material_readiness_pct"]
    df["supplier_risk"] = 100.0 - df["supplier_otif_pct"]

    # Pressure, not just level: late procurement matters most when material is
    # also unready.
    df["procurement_pressure"] = df["procurement_late_days"] * df["material_shortfall_pct"] / 100.0
    df["change_pressure"] = df["open_change_orders"] / df["contract_value_musd"].clip(lower=1.0)
    df["rfi_density"] = df["open_rfis"] / df["crew_size"].clip(lower=1)
    df["resource_gap"] = (1.0 - df["crew_fill_rate"]).clip(lower=0)
    df["rework_intensity"] = df["rework_hours_30d"] / df["crew_size"].clip(lower=1)
    df["critical_path"] = df["critical_path"].astype(int)

    # Month-over-month movement per activity. ``shift`` only looks backwards, so
    # this is safe at scoring time; the first snapshot for an activity gets NaN
    # and is filled with a neutral zero.
    df = df.sort_values(["activity_id", "snapshot_date"])
    grouped = df.groupby("activity_id", sort=False)
    df["progress_velocity_30d"] = grouped["actual_pct_complete"].diff().fillna(0.0)
    df["variance_trend"] = grouped["schedule_variance_days"].diff().fillna(0.0)
    df = df.sort_values(["snapshot_date", "project_id", "activity_id"]).reset_index(drop=True)

    # Skewed counts behave better on a log scale for the linear baseline.
    df["log_change_orders"] = np.log1p(df["open_change_orders"])
    df["log_rework_hours"] = np.log1p(df["rework_hours_30d"])
    df["log_rfis"] = np.log1p(df["open_rfis"])

    return df


def feature_columns(frame: pd.DataFrame, config: ModelingConfig | None = None) -> list[str]:
    """Columns that may enter the model, in a stable order."""

    cfg = config or ModelingConfig()
    excluded = set(cfg.id_columns) | {
        cfg.target,
        # Project-level constants: contract value already enters as
        # change_pressure's denominator; supplier reliability and contract size
        # would otherwise act as project identity rather than activity state.
        "contract_value_musd",
        "supplier_otif_pct",
        "supplier_risk",
        "planned_finish_date",
        "breach_next_30d",
        "actual_breach_date",
        "outcome",
        "closed_after_breach",
    }
    if cfg.feature_set == "core":
        return [c for c in CORE_FEATURES if c in frame.columns]

    cols = []
    for c in frame.columns:
        if c in excluded:
            continue
        if c in CATEGORICAL_FEATURES or pd.api.types.is_numeric_dtype(frame[c]):
            cols.append(c)
    return sorted(set(cols))


def split_masks(
    frame: pd.DataFrame, config: ModelingConfig, test_fraction: float = 0.25
) -> dict[str, pd.Series]:
    """Chronological train/calibration/out-of-time masks.

    The calibration slice is carved from the end of the training period, so the
    out-of-time window is scored exactly once with a model that never saw it.
    """

    dates = frame[config.time_column]
    cutoff = dates.quantile(1.0 - test_fraction)
    train_pool = dates < cutoff
    oot = ~train_pool

    if train_pool.sum() < config.min_rows_per_split or oot.sum() < config.min_rows_per_split:
        raise ValueError("Not enough rows on one side of the time cutoff")

    pool_dates = dates[train_pool]
    cal_cut = pool_dates.quantile(1.0 - config.calibration_fraction)
    cal = train_pool & (dates >= cal_cut)
    fit = train_pool & (dates < cal_cut)

    return {"fit": fit, "calibration": cal, "oot": oot}
