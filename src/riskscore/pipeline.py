"""End-to-end orchestration: data -> features -> splits -> models -> scoring."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import Config
from .data import generate_activities
from .evaluation import (
    bootstrap_ci,
    calibration_table,
    choose_threshold,
    classification_metrics,
    heuristic_reference,
    lift_table,
    subgroup_metrics,
)
from .explain import global_importance, shap_contributions
from .features import build_features, feature_columns, split_masks, validate_raw
from .models import (
    RiskModel,
    build_gradient_boosting,
    build_logistic,
    fit_with_calibration,
)
from .persistence import ScoringBundle, save_bundle
from .scoring import band_summary, project_summary, score_frame


def _load_frame(config: Config) -> tuple[pd.DataFrame, str]:
    path = config.data.data_path
    if path is not None:
        frame = pd.read_csv(path, parse_dates=["snapshot_date", "planned_finish_date"])
        return frame, f"csv:{path}"
    frame = generate_activities(config.data)
    return frame, "synthetic"


def run_pipeline(config: Config | None = None, artifacts_dir: Path | None = None) -> dict:
    """Run the full risk scoring pipeline and persist artifacts.

    Returns a dictionary of frames and metrics so the CLI, tests and notebooks
    can reuse a single run instead of re-deriving everything.
    """

    cfg = config or Config()
    out_dir = Path(artifacts_dir or cfg.data.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, source = _load_frame(cfg)
    raw = validate_raw(raw)
    raw.to_csv(out_dir / "activities_raw.csv", index=False)

    frame = build_features(raw, cfg.modeling)
    features = feature_columns(frame, cfg.modeling)

    masks = split_masks(frame, cfg.modeling, test_fraction=cfg.data.test_fraction)
    target = cfg.modeling.target

    X = frame[features]
    y = frame[target].to_numpy()

    X_fit, y_fit = X[masks["fit"]], y[masks["fit"].to_numpy()]
    X_cal, y_cal = X[masks["calibration"]], y[masks["calibration"].to_numpy()]
    X_oot, y_oot = X[masks["oot"]], y[masks["oot"].to_numpy()]

    logistic = fit_with_calibration(
        build_logistic(features, cfg.modeling),
        "logistic",
        X_fit,
        y_fit,
        X_cal,
        y_cal,
        cfg.modeling,
    )
    booster = fit_with_calibration(
        build_gradient_boosting(features, cfg.modeling),
        "gradient_boosting",
        X_fit,
        y_fit,
        X_cal,
        y_cal,
        cfg.modeling,
        feature_cols=features,
        monotonic=True,
    )

    # Operating thresholds are chosen on the calibration slice, never on the
    # out-of-time window.
    cal_preds = {m.name: m.predict_proba(X_cal) for m in (logistic, booster)}
    thresholds = {}
    for name, proba in cal_preds.items():
        threshold, _ = choose_threshold(
            y_cal,
            proba,
            cfg.modeling.cost_false_negative,
            cfg.modeling.cost_false_positive,
            max_review_rate=cfg.modeling.max_review_rate,
        )
        thresholds[name] = threshold

    # Champion selection uses calibration-slice PR-AUC with a Brier tie-break.
    cal_scores = {
        name: (
            average_precision_score(y_cal, proba),
            -float(np.mean((proba - y_cal) ** 2)),
        )
        for name, proba in cal_preds.items()
    }
    champion_name = max(cal_scores, key=lambda n: cal_scores[n])
    models: dict[str, RiskModel] = {"logistic": logistic, "gradient_boosting": booster}
    champion = models[champion_name]
    champion.threshold = thresholds[champion_name]

    oot_preds = {name: model.predict_proba(X_oot) for name, model in models.items()}
    comparison_rows = []
    for name in models:
        row = classification_metrics(y_oot, oot_preds[name], thresholds[name])
        row["model"] = name
        comparison_rows.append(row)

    heuristic = heuristic_reference(frame[masks["oot"]])
    comparison_rows.append(
        {
            "model": "planner_heuristic",
            "n": float(len(y_oot)),
            "base_rate": float(np.mean(y_oot)),
            "roc_auc": float(roc_auc_score(y_oot, heuristic)),
            "pr_auc": float(average_precision_score(y_oot, heuristic)),
            "brier": float("nan"),
            "log_loss": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "flagged_rate": float("nan"),
            "threshold": float("nan"),
        }
    )
    comparison = pd.DataFrame(comparison_rows)[
        [
            "model",
            "n",
            "base_rate",
            "roc_auc",
            "pr_auc",
            "brier",
            "log_loss",
            "precision",
            "recall",
            "flagged_rate",
            "threshold",
        ]
    ]
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    champion_proba = oot_preds[champion_name]
    auprc_ci = bootstrap_ci(
        y_oot,
        champion_proba,
        average_precision_score,
        n_boot=cfg.modeling.n_bootstrap,
        random_state=cfg.modeling.random_state,
    )
    roc_ci = bootstrap_ci(
        y_oot,
        champion_proba,
        roc_auc_score,
        n_boot=cfg.modeling.n_bootstrap,
        random_state=cfg.modeling.random_state,
    )

    cal_table = calibration_table(y_oot, champion_proba)
    cal_table.to_csv(out_dir / "calibration_table.csv", index=False)
    lifts = lift_table(y_oot, champion_proba)
    lifts.to_csv(out_dir / "lift_table.csv", index=False)

    _, curve = choose_threshold(
        y_oot,
        champion_proba,
        cfg.modeling.cost_false_negative,
        cfg.modeling.cost_false_positive,
        max_review_rate=cfg.modeling.max_review_rate,
    )
    curve.to_csv(out_dir / "cost_curve.csv", index=False)

    # Explain every scored row in the out-of-time window.
    oot_frame = frame[masks["oot"]].reset_index(drop=True)
    X_oot_reset = oot_frame[features]
    contributions = shap_contributions(champion, X_oot_reset)
    importance = global_importance(contributions)
    importance.to_csv(out_dir / "feature_importance.csv", index=False)

    subgroups = subgroup_metrics(oot_frame, champion_proba, cfg.modeling.target)
    subgroups.to_csv(out_dir / "subgroup_metrics.csv", index=False)

    scored = score_frame(
        oot_frame, champion_proba, cfg.modeling, champion.threshold, contributions
    )
    scored.to_csv(out_dir / "scored_activities_oot.csv", index=False)

    projects = project_summary(scored, cfg.modeling, champion.threshold)
    projects.to_csv(out_dir / "project_risk_summary.csv", index=False)

    bands = band_summary(scored, cfg.modeling)
    bands.to_csv(out_dir / "risk_band_summary.csv", index=False)

    metrics = {
        "source": source,
        "rows": len(frame),
        "activities": int(frame["activity_id"].nunique()),
        "projects": int(frame["project_id"].nunique()),
        "features": features,
        "splits": {name: int(mask.sum()) for name, mask in masks.items()},
        "champion": champion_name,
        "thresholds": thresholds,
        "calibration_used": {
            name: model.calibrator is not None for name, model in models.items()
        },
        "oot": {
            "roc_auc": float(roc_auc_score(y_oot, champion_proba)),
            "roc_auc_ci": roc_ci,
            "pr_auc": float(average_precision_score(y_oot, champion_proba)),
            "pr_auc_ci": auprc_ci,
            "ece": float(cal_table.attrs.get("ece", float("nan"))),
        },
        "config": {
            "data": {k: str(v) for k, v in asdict(cfg.data).items()},
            "modeling": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg.modeling).items()
            },
        },
    }
    bundle = ScoringBundle(
        model=champion,
        features=features,
        config=cfg,
        threshold=champion.threshold,
        trained_at=pd.Timestamp.now('UTC').isoformat(),
    )
    save_bundle(bundle, out_dir / "model_bundle.joblib")

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)

    return {
        "frame": frame,
        "scored": scored,
        "comparison": comparison,
        "calibration": cal_table,
        "lift": lifts,
        "cost_curve": curve,
        "importance": importance,
        "subgroups": subgroups,
        "projects": projects,
        "bands": bands,
        "metrics": metrics,
        "models": models,
        "champion": champion,
    }
