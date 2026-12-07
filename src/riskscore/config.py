"""Configuration objects for the risk scoring pipeline.

Every knob that changes model behaviour lives here so runs are reproducible
and auditable. Defaults are tuned for the bundled synthetic dataset; a real
deployment would keep the same structure but point ``data_path`` at a
governed extract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

RiskDomain = Literal["project_delivery"]


@dataclass(frozen=True)
class DataConfig:
    """Where the modelling frame comes from and how it is generated."""

    #: Directory holding inputs and outputs. Relative paths resolve from repo root.
    artifacts_dir: Path = Path("artifacts")
    #: Optional CSV extract. When ``None`` the synthetic generator is used.
    data_path: Path | None = None
    #: Seed for the synthetic generator (ignored for CSV extracts).
    seed: int = 20260101
    #: Number of synthetic projects and monthly snapshots per project.
    n_projects: int = 40
    snapshots_per_project: int = 14
    #: Fraction of the timeline held out for the out-of-time test window.
    test_fraction: float = 0.25


@dataclass(frozen=True)
class ModelingConfig:
    """Model, calibration and validation choices."""

    #: Columns that identify a row but must never enter the model.
    id_columns: tuple[str, ...] = ("activity_id", "project_id", "snapshot_date")
    #: Binary target: 1 = the activity breaches its next milestone in 30 days.
    target: str = "breach_next_30d"
    #: Column used for chronological splitting.
    time_column: str = "snapshot_date"

    #: Feature set: a curated core (default) or every engineered column.
    feature_set: Literal["core", "wide"] = "core"

    #: Calibration holdout carved from the *training* period only, so the
    #: out-of-time window stays untouched until final evaluation.
    calibration_fraction: float = 0.2
    #: Minimum rows required in every split.
    min_rows_per_split: int = 200

    #: Probability calibration. Sigmoid (Platt) is smoother than isotonic on the
    #: small calibration slices this project usually sees.
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid"

    #: Cost of missing a risky activity vs. the cost of one unnecessary review.
    #: Used to pick the operating threshold; 8:1 is a typical review-cost ratio.
    cost_false_negative: float = 12.0
    cost_false_positive: float = 1.0

    #: Review capacity as a share of scored rows. A threshold that flags more
    #: than the planning team can absorb is not an operating point, however
    #: good its cost curve looks.
    max_review_rate: float = 0.15

    #: Scorecard scaling: score = offset + factor * ln(odds_good_bad).
    scorecard_base_score: int = 600
    scorecard_base_odds: float = 20.0
    scorecard_points_to_double: int = 40
    scorecard_min: int = 300
    scorecard_max: int = 850

    #: Risk band cut points on the calibrated probability scale.
    band_cuts: tuple[float, ...] = (0.05, 0.12, 0.25, 0.45)
    band_labels: tuple[str, ...] = ("A - Low", "B - Moderate", "C - Elevated", "D - High", "E - Severe")

    #: Monotonic direction hints for the gradient boosting model. ``+1`` means
    #: "more of this feature can only increase predicted risk". Enforcing these
    #: keeps the scorecard defensible in review.
    monotonic_increases: tuple[str, ...] = (
        "schedule_variance_days",
        "procurement_late_days",
        "open_change_orders",
        "open_rfis",
        "rework_hours_30d",
        "rework_intensity",
        "progress_gap_pct",
    )

    random_state: int = 7
    n_bootstrap: int = 400
    min_band_size: int = 25


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    modeling: ModelingConfig = field(default_factory=ModelingConfig)
    domain: RiskDomain = "project_delivery"


DEFAULT_CONFIG = Config()
