"""Markdown run summary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _md_table(frame: pd.DataFrame, columns: list[str] | None = None, floatfmt: str = "{:.3f}") -> str:
    """Small markdown table writer so the summary has no extra dependency."""

    table = frame[columns] if columns else frame
    headers = [str(c) for c in table.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in table.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                if pd.isna(value):
                    cells.append("")
                elif value.is_integer() and abs(value) >= 1:
                    cells.append(str(int(value)))
                else:
                    cells.append(floatfmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_run_summary(results: dict, out_dir: Path) -> Path:
    """Persist ``run_summary.md`` describing the latest run."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = results["metrics"]
    champion = metrics["champion"]
    threshold = metrics["thresholds"][champion]

    comparison = results["comparison"].copy()
    comparison["threshold"] = comparison["threshold"].map(
        lambda v: "" if pd.isna(v) else f"{v:.3f}"
    )

    bands = results["bands"].copy()
    top_projects = results["projects"].head(8)

    lines = [
        "# Run summary",
        "",
        f"- Data source: `{metrics['source']}`",
        f"- Rows: {metrics['rows']:,} | activities: {metrics['activities']:,} | projects: {metrics['projects']:,}",
        f"- Splits (rows): {metrics['splits']}",
        f"- Champion: **{champion}** at threshold {threshold:.3f}",
        (f"- Out-of-time PR-AUC: {metrics['oot']['pr_auc']:.3f} "
        f"(95% CI {metrics['oot']['pr_auc_ci'][0]:.3f}-{metrics['oot']['pr_auc_ci'][1]:.3f})"),
        (f"- Out-of-time ROC-AUC: {metrics['oot']['roc_auc']:.3f} "
        f"(95% CI {metrics['oot']['roc_auc_ci'][0]:.3f}-{metrics['oot']['roc_auc_ci'][1]:.3f})"),
        f"- Expected calibration error: {metrics['oot']['ece']:.3f}",
        "",
        "## Out-of-time comparison",
        "",
        _md_table(
            comparison,
            ["model", "roc_auc", "pr_auc", "brier", "precision", "recall", "flagged_rate", "threshold"],
        ),
        "",
        "The planner heuristic is a hand-weighted rank of the same columns. It has no",
        "probabilities, so Brier and log loss are blank for that row.",
        "",
        "## Calibration",
        "",
        _md_table(results["calibration"], ["n", "mean_predicted", "observed_rate", "gap"]),
        "",
        f"ECE: {results['calibration'].attrs.get('ece', float('nan')):.3f}. A gap near zero means the",
        "predicted rate can be read as an expected breach rate, not just a ranking.",
        "",
        "## Lift by score decile",
        "",
        _md_table(
            results["lift"],
            ["decile", "n", "breaches", "breach_rate", "lift", "cumulative_capture"],
        ),
        "",
        "## Top drivers",
        "",
        _md_table(results["importance"], ["feature", "mean_abs_contribution", "share"], floatfmt="{:.4f}"),
        "",
        "## Risk bands (out-of-time rows)",
        "",
        _md_table(
            bands,
            ["risk_band", "rows", "mean_probability", "mean_score", "observed_breach_rate"],
        ),
        "",
        "## Projects by mean risk",
        "",
        _md_table(
            top_projects,
            ["project_id", "activities", "mean_probability", "mean_score", "expected_breaches", "high_risk_rows"],
        ),
        "",
        "## Notes",
        "",
        "- Thresholds come from the calibration slice; the out-of-time window is scored once.",
        "- Calibration is Platt scaling by default; isotonic is available but flattens",
        "  extremes on small slices, so check the calibration table on every refresh.",
        "- The synthetic generator is illustrative. Do not quote these metrics as evidence",
        "  of real-world performance.",
    ]

    path = out_dir / "run_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
