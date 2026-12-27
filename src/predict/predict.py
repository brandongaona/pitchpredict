"""Predict upcoming Premier League fixtures with the production model.

Refresh data first so features include the latest results:

    python -m src.data.pipeline
    python -m src.features.build
    python -m src.predict.predict [--days 10] [--model poisson_v1]

Writes reports/predictions/predictions_<date>.csv and appends every
prediction, with the time it was made, to reports/predictions/prediction_log.csv
(an audit trail showing predictions existed before kickoff).

Only each team's NEXT fixture is predicted (within ``production.max_days_ahead``
days): features for a later fixture would ignore the match in between.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta

import pandas as pd

from src.config import load_config, project_path, setup_logging
from src.features.build import assert_features_current
from src.models.data import data_timestamp
from src.predict.engine import load_production_model, predict_matches

logger = logging.getLogger(__name__)

OUT_DIR = project_path("reports") / "predictions"


def next_match_per_team(fixtures: pd.DataFrame, now: pd.Timestamp, days: int) -> pd.DataFrame:
    """Fixtures in (now, now + days] where NEITHER team has an earlier unplayed
    fixture. A later match's form, Elo, rest-day and congestion features would
    otherwise ignore the result of the match in between, so it is predicted
    only once that result is in the data.

    Past-cutoff fixtures without a result mean the data is stale; they are
    skipped with a warning (and block their teams' later fixtures).
    """
    stale = fixtures[fixtures["cutoff_utc"] <= now]
    if len(stale):
        logger.warning(
            "%d fixtures already started but have no result: refresh the data", len(stale)
        )
    ordered = fixtures.sort_values(["cutoff_utc", "match_id"])
    seen: set[str] = set()
    keep = []
    for idx, row in ordered.iterrows():
        teams = {row["home_team"], row["away_team"]}
        if row["cutoff_utc"] > now and not teams & seen:
            keep.append(idx)
        seen |= teams
    window = ordered.loc[keep]
    return window[window["cutoff_utc"] <= now + timedelta(days=days)]


def main() -> None:
    cfg = load_config()["production"]
    parser = argparse.ArgumentParser(description="Predict upcoming fixtures.")
    parser.add_argument("--days", type=int, default=cfg["max_days_ahead"])
    parser.add_argument("--model", default=cfg["primary"])
    args = parser.parse_args()
    setup_logging()
    if args.days > cfg["max_days_ahead"]:
        raise SystemExit(f"--days is capped at {cfg['max_days_ahead']} (see module docstring)")

    assert_features_current()
    now = pd.Timestamp(datetime.now(UTC))
    fixtures = pd.read_parquet(project_path("processed") / "features_fixtures.parquet")
    window = next_match_per_team(fixtures, now, args.days)
    if window.empty:
        logger.info("No fixtures in the next %d days", args.days)
        return
    preds = predict_matches(load_production_model(args.model), window)
    preds.insert(0, "predicted_at_utc", now.isoformat(timespec="seconds"))
    preds["data_built_at_utc"] = data_timestamp()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds.drop(columns=["target"], errors="ignore").to_csv(
        OUT_DIR / f"predictions_{now:%Y%m%d}.csv", index=False
    )
    log = OUT_DIR / "prediction_log.csv"
    preds.drop(columns=["target"], errors="ignore").to_csv(
        log, mode="a", header=not log.exists(), index=False
    )

    show = preds[
        [
            "kickoff_utc",
            "home_team",
            "away_team",
            "p_home",
            "p_draw",
            "p_away",
            "exp_goals_home",
            "exp_goals_away",
            "top_scorelines",
        ]
    ].copy()
    show["kickoff_utc"] = pd.to_datetime(show["kickoff_utc"]).dt.strftime("%a %d %b %H:%M")
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
