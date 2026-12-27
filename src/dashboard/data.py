"""Data layer for the dashboard: plain functions returning DataFrames.

Kept free of Streamlit so it can be unit-tested. Everything is read from
files the pipeline already produced; predictions go through the same
hash-checked engine as the command-line tool. Nothing here fits a model or
scores the forward test (that only happens in src.predict.forward_eval).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from src.config import load_config, project_path
from src.predict.engine import load_production_model, predict_matches
from src.predict.predict import next_match_per_team
from src.predict.production import FORWARD_DIR, PROTOCOL_PATH

REPORTS = project_path("reports")
PROCESSED = project_path("processed")
MAX_SHOWN_GOALS = 5  # scoreline grid shows 0..5; the rest is folded into "6+"


def primary_model_name() -> str:
    return load_config()["production"]["primary"]


def load_fixture_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "features_fixtures.parquet")


def load_match_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "features_matches.parquet")


def freshness(matches: pd.DataFrame) -> dict:
    """When the data was built and the latest result it contains."""
    schema = json.loads((PROCESSED / "feature_schema.json").read_text())
    return {
        "built_at_utc": schema["built_at_utc"],
        "latest_result": pd.to_datetime(matches["match_date"]).max(),
    }


def upcoming_predictions(
    fixtures: pd.DataFrame, now: pd.Timestamp | None = None, model_name: str | None = None
) -> tuple[pd.DataFrame, dict]:
    """Each team's next fixture, predicted by the production model."""
    now = now or pd.Timestamp(datetime.now(UTC))
    days = load_config()["production"]["max_days_ahead"]
    window = next_match_per_team(fixtures, now, days)
    artifact = load_production_model(model_name or primary_model_name())
    if window.empty:
        return pd.DataFrame(), artifact
    preds = predict_matches(artifact, window).merge(
        window[["match_id", "home_elo", "away_elo"]], on="match_id", how="left"
    )
    return preds, artifact


def scoreline_grid(artifact: dict, fixture: pd.DataFrame) -> pd.DataFrame:
    """Score probabilities for one fixture: rows = home goals, columns = away
    goals, 0..MAX_SHOWN_GOALS plus a final '6+' bucket so the grid sums to 1."""
    grid = artifact["model"].score_matrix(fixture[artifact["features"]])[0]
    k = MAX_SHOWN_GOALS + 1
    folded = np.zeros((k + 1, k + 1))
    folded[:k, :k] = grid[:k, :k]
    folded[k, :k] = grid[k:, :k].sum(axis=0)
    folded[:k, k] = grid[:k, k:].sum(axis=1)
    folded[k, k] = grid[k:, k:].sum()
    labels = [str(i) for i in range(k)] + [f"{k}+"]
    return pd.DataFrame(folded, index=labels, columns=labels)


def current_elo(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Each club's rating going into its next fixture (= its current rating)."""
    cols = ["cutoff_utc", "team", "elo"]
    ratings = pd.concat(
        [
            fixtures[["cutoff_utc", "home_team", "home_elo"]].set_axis(cols, axis=1),
            fixtures[["cutoff_utc", "away_team", "away_elo"]].set_axis(cols, axis=1),
        ]
    ).sort_values("cutoff_utc", kind="stable")  # home and away rows interleaved by time
    first = ratings.groupby("team", sort=False)["elo"].first().reset_index()
    return first.sort_values("elo", ascending=False).reset_index(drop=True)


def elo_history(matches: pd.DataFrame) -> pd.DataFrame:
    """Long table (date, team, elo): every club's pre-match rating over time."""
    cols = ["match_date", "season"]
    long = pd.concat(
        [
            matches[cols + ["home_team", "home_elo"]].set_axis(cols + ["team", "elo"], axis=1),
            matches[cols + ["away_team", "away_elo"]].set_axis(cols + ["team", "elo"], axis=1),
        ]
    )
    long["match_date"] = pd.to_datetime(long["match_date"])
    return long.sort_values(["team", "match_date"]).reset_index(drop=True)


def performance_tables() -> dict[str, pd.DataFrame]:
    """Phase 4 outputs: out-of-sample 2018-24, the one-time test, reliability."""
    models = REPORTS / "models"
    names = {
        "oos": "phase4_overall.csv",
        "test": "test_overall.csv",
        "test_by_season": "test_by_season.csv",
        "oos_by_season": "phase4_by_season.csv",
        "reliability": "phase4_reliability.csv",
        "test_confidence": "test_confidence.csv",
        "test_paired": "test_paired.csv",
    }
    return {k: pd.read_csv(models / v) for k, v in names.items() if (models / v).exists()}


def forward_status(matches: pd.DataFrame) -> dict:
    """Registration details and progress; scores only if forward_eval has run."""
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    season = protocol["forward_test_season"]
    history_path = FORWARD_DIR / "forward_history.csv"
    return {
        "protocol": protocol,
        "completed": int((matches["season_start_year"] == season).sum()),
        "history": pd.read_csv(history_path) if history_path.exists() else None,
    }


def prediction_track_record(matches: pd.DataFrame) -> pd.DataFrame:
    """The prediction log joined to results once the matches are played.

    Re-running the predictor logs a match again, so only the last prediction
    per match and model counts; otherwise re-runs would be scored twice.
    """
    log_path = REPORTS / "predictions" / "prediction_log.csv"
    if not log_path.exists():
        return pd.DataFrame()
    log = (
        pd.read_csv(log_path)
        .sort_values("predicted_at_utc", kind="stable")
        .drop_duplicates(["match_id", "model"], keep="last")
        .reset_index(drop=True)
    )
    results = matches[["match_id", "target"]].rename(columns={"target": "outcome"})
    out = log.merge(results, on="match_id", how="left")
    played = out["outcome"].notna()
    probs = out[["p_away", "p_draw", "p_home"]].to_numpy()
    idx = out.loc[played, "outcome"].astype(int).to_numpy()
    out["log_loss"] = np.nan
    out.loc[played, "log_loss"] = -np.log(probs[played.to_numpy(), idx])
    out["result"] = out["outcome"].map({0: "Away win", 1: "Draw", 2: "Home win"})
    return out
