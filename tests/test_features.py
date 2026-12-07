import numpy as np
import pandas as pd
import pytest

from riskscore.config import DataConfig, ModelingConfig
from riskscore.data import generate_activities
from riskscore.features import (
    LeakageError,
    build_features,
    feature_columns,
    split_masks,
    validate_raw,
)


@pytest.fixture(scope="module")
def raw():
    return validate_raw(generate_activities(DataConfig(n_projects=14, snapshots_per_project=10, seed=9)))


def test_derived_features_exist(raw):
    frame = build_features(raw)
    for column in (
        "days_to_milestone",
        "progress_gap_pct",
        "material_shortfall_pct",
        "procurement_pressure",
        "resource_gap",
        "progress_velocity_30d",
    ):
        assert column in frame.columns
    assert (frame["progress_gap_pct"] >= 0).all()
    assert frame["progress_gap_pct"].notna().all()


def test_progress_gap_matches_definition(raw):
    frame = build_features(raw)
    expected = (frame["planned_pct_complete"] - frame["actual_pct_complete"]).clip(lower=0)
    np.testing.assert_allclose(
        frame["progress_gap_pct"].to_numpy(), expected.round(10).to_numpy(), atol=1e-9
    )


def test_feature_columns_exclude_identifiers_and_target(raw):
    frame = build_features(raw)
    cols = feature_columns(frame)
    for forbidden in ("activity_id", "project_id", "snapshot_date", "breach_next_30d", "planned_finish_date"):
        assert forbidden not in cols
    assert "progress_gap_pct" in cols


def test_leakage_guard_rejects_target_as_feature(raw):
    frame = build_features(raw)
    frame = frame.rename(columns={"breach_next_30d": "breach_next_30d"})
    # A future outcome column must never be usable as a predictor.
    frame["actual_breach_date"] = "2025-01-01"
    with pytest.raises(LeakageError):
        build_features(frame)


def test_split_is_chronological(raw):
    frame = build_features(raw)
    masks = split_masks(frame, ModelingConfig(), test_fraction=0.25)
    fit_max = frame.loc[masks["fit"], "snapshot_date"].max()
    oot_min = frame.loc[masks["oot"], "snapshot_date"].min()
    assert fit_max < oot_min
    assert frame.loc[masks["fit"]].index.intersection(frame.loc[masks["oot"]].index).empty
    assert frame.loc[masks["calibration"], "snapshot_date"].min() >= fit_max


def test_validate_rejects_bad_frames(raw):
    broken = raw.drop(columns=["crew_fill_rate"])
    with pytest.raises(ValueError):
        validate_raw(broken)

    bad_label = raw.copy()
    bad_label.loc[0, "breach_next_30d"] = 2
    with pytest.raises(ValueError):
        validate_raw(bad_label)

    dupe = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        validate_raw(dupe)
