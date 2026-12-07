"""End-to-end smoke test on a small synthetic portfolio."""

from pathlib import Path

import pandas as pd

from riskscore.config import Config, DataConfig
from riskscore.pipeline import run_pipeline


def _small_config(tmp_path: Path) -> Config:
    return Config(
        data=DataConfig(
            n_projects=18,
            snapshots_per_project=14,
            seed=42,
            artifacts_dir=tmp_path,
            test_fraction=0.25,
        )
    )


def test_pipeline_produces_artifacts_and_sane_metrics(tmp_path):
    cfg = _small_config(tmp_path)
    results = run_pipeline(cfg, artifacts_dir=tmp_path)

    metrics = results["metrics"]
    assert metrics["rows"] > 500
    assert metrics["champion"] in {"logistic", "gradient_boosting"}
    assert 0.5 < metrics["oot"]["roc_auc"] < 1.0
    assert 0.0 < metrics["oot"]["ece"] < 0.15

    expected = [
        "model_comparison.csv",
        "calibration_table.csv",
        "lift_table.csv",
        "feature_importance.csv",
        "scored_activities_oot.csv",
        "project_risk_summary.csv",
        "risk_band_summary.csv",
        "cost_curve.csv",
        "metrics.json",
    ]
    for name in expected:
        assert (tmp_path / name).exists(), name

    scored = pd.read_csv(tmp_path / "scored_activities_oot.csv")
    assert scored["risk_score"].between(300, 850).all()
    assert scored["reason_codes"].notna().all()
    assert (scored["risk_probability"] > 0).all()
    assert (scored["risk_probability"] < 1).all()


def test_calibration_table_covers_scores(tmp_path):
    cfg = _small_config(tmp_path / "cal")
    results = run_pipeline(cfg, artifacts_dir=tmp_path / "cal")
    table = results["calibration"]
    assert table["n"].sum() == len(results["scored"])
    assert table.attrs["ece"] < 0.1


def test_saved_bundle_scores_unlabelled_extract(tmp_path):
    from riskscore.data import generate_activities
    from riskscore.persistence import load_bundle, score_new_frame

    cfg = _small_config(tmp_path / "bundle")
    run_pipeline(cfg, artifacts_dir=tmp_path / "bundle")

    bundle = load_bundle(tmp_path / "bundle" / "model_bundle.joblib")
    unlabelled = generate_activities(cfg.data).drop(columns=["breach_next_30d"])
    scored = score_new_frame(bundle, unlabelled)

    assert len(scored) == len(unlabelled)
    assert {"risk_probability", "risk_score", "risk_band", "reason_codes"}.issubset(scored.columns)
    assert scored["risk_score"].between(300, 850).all()
