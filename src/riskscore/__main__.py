"""Command line entry point: ``python -m riskscore``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import Config, DataConfig, ModelingConfig
from .persistence import load_bundle, score_new_frame
from .pipeline import run_pipeline
from .report import write_run_summary


def _train(args: argparse.Namespace) -> int:
    cfg = Config(
        data=DataConfig(
            data_path=args.data,
            seed=args.seed,
            n_projects=args.projects,
            test_fraction=args.test_fraction,
            artifacts_dir=args.artifacts,
        ),
        modeling=ModelingConfig(),
    )

    results = run_pipeline(cfg, artifacts_dir=args.artifacts)
    summary_path = write_run_summary(results, args.artifacts)

    if not args.quiet:
        metrics = results["metrics"]
        print(f"rows={metrics['rows']} activities={metrics['activities']} projects={metrics['projects']}")
        print(results["comparison"].to_string(index=False))
        print(f"champion={metrics['champion']} threshold={metrics['thresholds'][metrics['champion']]:.3f}")
        print(f"summary written to {summary_path}")
    return 0


def _score(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.bundle)
    frame = pd.read_csv(args.data, parse_dates=["snapshot_date", "planned_finish_date"])
    scored = score_new_frame(bundle, frame)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.out, index=False)

    if not args.quiet:
        flagged = int(scored["flagged"].sum())
        print(f"scored {len(scored)} rows from {args.data}")
        print(f"flagged {flagged} ({flagged / max(len(scored), 1):.1%}) at threshold {bundle.threshold:.3f}")
        print(f"written to {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="riskscore",
        description="Train, calibrate and score a project-delivery risk model.",
    )
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser("run", help="Train, evaluate and score the out-of-time window")
    train.add_argument("--data", type=Path, default=None, help="CSV extract; omit for synthetic data")
    train.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    train.add_argument("--seed", type=int, default=DataConfig.seed)
    train.add_argument("--projects", type=int, default=DataConfig.n_projects)
    train.add_argument(
        "--test-fraction",
        type=float,
        default=DataConfig.test_fraction,
        help="Share of the timeline held out for the out-of-time window",
    )
    train.add_argument("--quiet", action="store_true")

    score = sub.add_parser("score", help="Score a new extract with a saved bundle")
    score.add_argument("--bundle", type=Path, default=Path("artifacts/model_bundle.joblib"))
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--out", type=Path, default=Path("artifacts/scored_new.csv"))
    score.add_argument("--quiet", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "score":
        return _score(args)
    if args.command == "run":
        return _train(args)

    # No subcommand: default to a full run.
    return _train(
        argparse.Namespace(
            data=None,
            artifacts=Path("artifacts"),
            seed=DataConfig.seed,
            projects=DataConfig.n_projects,
            test_fraction=DataConfig.test_fraction,
            quiet=False,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
