import numpy as np
import pandas as pd
import pytest

from riskscore.config import ModelingConfig
from riskscore.scoring import (
    assign_bands,
    band_summary,
    probability_to_score,
    project_summary,
    reason_codes,
    score_frame,
)


@pytest.fixture
def cfg():
    return ModelingConfig()


def test_score_is_monotone_in_probability(cfg):
    probs = np.array([0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95])
    scores = probability_to_score(probs, cfg)
    assert np.all(np.diff(scores) < 0)
    assert scores.min() >= cfg.scorecard_min
    assert scores.max() <= cfg.scorecard_max


def test_bands_are_ordered(cfg):
    probs = np.array([0.01, 0.08, 0.2, 0.35, 0.9])
    bands = assign_bands(probs, cfg)
    assert list(bands) == list(cfg.band_labels)


def test_reason_codes_pick_largest_contributors():
    contributions = pd.DataFrame(
        {
            "progress_gap_pct": [3.0],
            "procurement_late_days": [1.0],
            "open_rfis": [0.4],
        }
    )
    codes = reason_codes(contributions)
    assert len(codes) == 1
    assert codes[0].startswith("progress behind plan")
    assert "late procurement" in codes[0]


def test_score_frame_flags_at_threshold(cfg):
    frame = pd.DataFrame({"activity_id": ["a", "b", "c"], "breach_next_30d": [0, 1, 0]})
    probs = np.array([0.06, 0.32, 0.14])
    scored = score_frame(frame, probs, cfg, threshold=0.1)
    assert scored["flagged"].tolist() == [0, 1, 1]
    order = scored.sort_values("risk_probability")
    assert order["risk_score"].is_monotonic_decreasing


def test_band_summary_reports_observed_rates(cfg):
    frame = pd.DataFrame({"activity_id": list("abcd"), "breach_next_30d": [0, 1, 1, 1]})
    scored = score_frame(frame, np.array([0.01, 0.2, 0.6, 0.9]), cfg, threshold=0.1)
    table = band_summary(scored, cfg)
    assert table["rows"].sum() == 4
    assert table["observed_breach_rate"].iloc[-1] == 1.0


def test_project_summary_ranks_by_risk(cfg):
    frame = pd.DataFrame(
        {
            "project_id": ["p1", "p1", "p2", "p2"],
            "activity_id": ["a", "b", "c", "d"],
            "breach_next_30d": [0, 1, 0, 0],
        }
    )
    scored = score_frame(frame, np.array([0.1, 0.5, 0.02, 0.03]), cfg, threshold=0.2)
    summary = project_summary(scored, cfg, threshold=0.2)
    assert summary.iloc[0]["project_id"] == "p1"
    assert summary["expected_breaches"].sum() == pytest.approx(0.65, abs=1e-6)
