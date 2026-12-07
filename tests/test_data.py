import pandas as pd

from riskscore.config import DataConfig
from riskscore.data import generate_activities
from riskscore.features import REQUIRED_COLUMNS


def test_generator_is_deterministic():
    a = generate_activities(DataConfig(n_projects=8, snapshots_per_project=8, seed=11))
    b = generate_activities(DataConfig(n_projects=8, snapshots_per_project=8, seed=11))
    pd.testing.assert_frame_equal(a, b)


def test_schema_and_ranges():
    frame = generate_activities(DataConfig(n_projects=10, snapshots_per_project=10, seed=3))
    assert set(REQUIRED_COLUMNS).issubset(frame.columns)
    assert frame["breach_next_30d"].isin([0, 1]).all()
    assert frame["material_readiness_pct"].between(0, 100).all()
    assert frame["actual_pct_complete"].between(0, 100).all()
    assert not frame.duplicated(["activity_id", "snapshot_date"]).any()


def test_base_rate_is_plausible():
    frame = generate_activities(DataConfig())
    rate = frame["breach_next_30d"].mean()
    assert 0.04 < rate < 0.22, rate


def test_labels_are_not_constant_within_projects():
    frame = generate_activities(DataConfig(n_projects=12, snapshots_per_project=10, seed=5))
    per_project = frame.groupby("project_id")["breach_next_30d"].mean()
    assert per_project.nunique() > 1
