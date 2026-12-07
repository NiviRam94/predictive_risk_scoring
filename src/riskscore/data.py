"""Synthetic activity-level risk data.

The generator exists so the repository runs end-to-end without client data.
It is deliberately *causal* rather than random: milestones slip because
materials arrive late, because rework eats hours, because crews are short, and
because change orders pile up. Only the magnitudes are invented.

Replace this module wholesale with a governed extract in a real deployment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DataConfig

DISCIPLINES = ("Civil", "Mechanical", "Electrical", "Piping", "Instrumentation")
PHASES = ("Engineering", "Procurement", "Fabrication", "Installation", "Commissioning")

_DISCIPLINE_WEIGHTS = (0.10, 0.30, 0.15, 0.33, 0.12)
_PHASE_WEIGHTS = (0.22, 0.20, 0.24, 0.24, 0.10)

#: Intercept chosen so the synthetic base rate lands near 12%, close to the
#: breach rate a healthy portfolio would show on a monthly as-of extract.
_INTERCEPT = -5.35


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class _ActivityState:
    """Slow-moving fields carried from one monthly snapshot to the next."""

    material_readiness: float
    procurement_late: float
    crew_fill: float
    rework: float
    change_orders: float
    rfis: float

    def drift(self, rng: np.random.Generator) -> _ActivityState:
        return _ActivityState(
            material_readiness=float(np.clip(self.material_readiness + rng.normal(2.2, 3.5), 5, 100)),
            procurement_late=float(max(0.0, self.procurement_late * 0.85 + rng.normal(0.6, 2.6))),
            crew_fill=float(np.clip(self.crew_fill + rng.normal(0, 0.05), 0.35, 1.15)),
            rework=float(max(0.0, self.rework * 0.9 + rng.normal(2.0, 7.0))),
            change_orders=float(max(0.0, self.change_orders + rng.poisson(0.12) - rng.poisson(0.08))),
            rfis=float(max(0.0, self.rfis + rng.poisson(0.25) - rng.poisson(0.22))),
        )


def generate_activities(config: DataConfig | None = None) -> pd.DataFrame:
    """Return a tidy activity/snapshot frame with a binary breach label.

    Each row is one activity observed at one monthly snapshot. Every feature is
    something a planner would know on the snapshot date; the label describes the
    following 30 days and is only observed later. That ordering is what makes a
    chronological split meaningful.
    """

    cfg = config or DataConfig()
    rng = np.random.default_rng(cfg.seed)

    n_projects = cfg.n_projects
    grid = pd.date_range("2024-06-01", periods=cfg.snapshots_per_project + 1, freq="MS")
    project_start = grid[0]

    project_quality = rng.normal(0.0, 0.9, n_projects)      # + = healthier project
    supplier_reliability = rng.beta(5.0, 2.0, n_projects)    # 0..1
    contract_value = np.clip(rng.lognormal(3.2, 0.7, n_projects), 5, 900)

    rows: list[dict[str, object]] = []

    for p in range(n_projects):
        project_id = f"PRJ-{p + 1:03d}"
        n_activities = int(rng.integers(14, 30))
        phases = rng.choice(PHASES, size=n_activities, p=_PHASE_WEIGHTS)
        disciplines = rng.choice(DISCIPLINES, size=n_activities, p=_DISCIPLINE_WEIGHTS)
        durations = rng.integers(20, 120, n_activities)
        offsets = rng.integers(0, 330, n_activities)
        critical = rng.random(n_activities) < 0.28
        crew_sizes = np.maximum(3, rng.normal(22, 8, n_activities)).astype(int)

        for a in range(n_activities):
            activity_id = f"{project_id}-A{a + 1:03d}"
            discipline = str(disciplines[a])
            phase = str(phases[a])
            activity_start = (project_start + pd.Timedelta(days=int(offsets[a]))).normalize()
            planned_finish = (activity_start + pd.Timedelta(days=int(durations[a]))).normalize()
            crew_size = int(crew_sizes[a])

            # Harder scopes sit in piping/mechanical and late-phase work.
            difficulty = (
                rng.normal(0.0, 0.55)
                + (0.35 if discipline in ("Piping", "Mechanical") else 0.0)
                + (0.30 if phase in ("Installation", "Commissioning") else 0.0)
            )

            state = _ActivityState(
                material_readiness=float(np.clip(rng.normal(72, 18), 5, 100)),
                procurement_late=float(max(0.0, rng.normal(6, 9))),
                crew_fill=float(np.clip(rng.normal(0.86, 0.12), 0.35, 1.15)),
                rework=float(max(0.0, rng.normal(18, 20))),
                change_orders=float(max(0, rng.poisson(1.1))),
                rfis=float(max(0, rng.poisson(2.2))),
            )

            for snapshot in grid:
                planned_pct = float(
                    np.clip(100 * max(0.0, (snapshot - activity_start).days) / int(durations[a]), 0, 100)
                )
                in_window = (
                    snapshot >= activity_start - pd.Timedelta(days=45)
                    and snapshot <= planned_finish + pd.Timedelta(days=15)
                )

                if in_window:
                    drag = (
                        0.55 * state.procurement_late
                        + 22.0 * max(0.0, 0.9 - state.crew_fill)
                        + 0.06 * state.rework
                        + 0.9 * max(0.0, 78 - state.material_readiness)
                        + 1.1 * max(0.0, -project_quality[p]) * 6
                    )
                    actual_pct = float(
                        np.clip(
                            planned_pct - drag + rng.normal(0, 6) - 0.4 * difficulty * 10,
                            0,
                            100,
                        )
                    )
                    progress_gap = planned_pct - actual_pct
                    days_to_milestone = int((planned_finish - snapshot).days)
                    schedule_variance = float(
                        max(0.0, progress_gap * 1.6 + rng.normal(0, 4) + 0.4 * state.procurement_late)
                    )

                    logit = (
                        _INTERCEPT
                        + 0.052 * progress_gap
                        + 0.028 * schedule_variance
                        + 0.020 * state.procurement_late
                        + 0.028 * max(0.0, 78 - state.material_readiness)
                        + 1.7 * max(0.0, 0.85 - state.crew_fill)
                        + 0.011 * state.rework
                        + 0.20 * state.change_orders
                        + 0.075 * state.rfis
                        + 0.55 * max(0.0, -project_quality[p])
                        + 0.20 * difficulty
                        + 0.45 * (1.0 - supplier_reliability[p])
                        + (0.30 if critical[a] else 0.0)
                        - 0.004 * max(0, days_to_milestone)
                        + rng.normal(0, 0.35)
                    )
                    label = int(rng.random() < _sigmoid(logit))

                    rows.append(
                        {
                            "project_id": project_id,
                            "activity_id": activity_id,
                            "snapshot_date": snapshot.normalize(),
                            "planned_finish_date": planned_finish,
                            "discipline": discipline,
                            "phase": phase,
                            "critical_path": bool(critical[a]),
                            "contract_value_musd": round(float(contract_value[p]), 2),
                            "planned_pct_complete": round(planned_pct, 1),
                            "actual_pct_complete": round(actual_pct, 1),
                            "schedule_variance_days": round(schedule_variance, 1),
                            "material_readiness_pct": round(state.material_readiness, 1),
                            "procurement_late_days": round(state.procurement_late, 1),
                            "crew_fill_rate": round(state.crew_fill, 3),
                            "rework_hours_30d": round(state.rework, 1),
                            "open_change_orders": int(state.change_orders),
                            "open_rfis": int(state.rfis),
                            "supplier_otif_pct": round(float(supplier_reliability[p]) * 100, 1),
                            "crew_size": crew_size,
                            "breach_next_30d": label,
                        }
                    )

                state = state.drift(rng)

    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["snapshot_date", "project_id", "activity_id"]).reset_index(drop=True)
    return frame


def write_synthetic_csv(path, config: DataConfig | None = None) -> pd.DataFrame:
    """Generate the synthetic frame and write it to ``path`` as CSV."""

    frame = generate_activities(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
