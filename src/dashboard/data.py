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

from src.config import PROJECT_ROOT, load_config, project_path
from src.predict.engine import load_production_model, predict_matches
from src.predict.predict import next_match_per_team
from src.predict.production import FORWARD_DIR, PROTOCOL_PATH, restored_hashes, sha256
from src.predict.records import PREDICTIONS_DIR, load_records, source_metadata
from src.predict.refresh import overdue_fixtures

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


def model_versions() -> pd.DataFrame:
    """The frozen models, and whether each file here is the registered one."""
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    roles = {primary_model_name(): "Production", "poisson_v2": "Challenger"}
    rows = []
    for name, role in roles.items():
        entry = protocol["models"][name]
        path = PROJECT_ROOT / entry["file"]
        if not path.exists():
            state = "missing"
        elif sha256(path) == entry["sha256"]:
            state = "registered file"
        elif sha256(path) == restored_hashes().get(name):
            state = "restored, same predictions"
        else:
            state = "ALTERED"
        rows.append(
            {
                "model": name,
                "role": role,
                "version": entry["sha256"][:8],
                "registered": protocol["registered_at_utc"][:10],
                "file": state,
            }
        )
    return pd.DataFrame(rows)


def data_status(fixtures: pd.DataFrame, now: pd.Timestamp | None = None) -> dict:
    """How fresh the data is, and plain-language warnings if it isn't."""
    now = now or pd.Timestamp(datetime.now(UTC))
    limit = load_config()["production"]["refresh"]["max_source_age_hours"]
    warnings, ages = [], {}
    meta = source_metadata()
    for key, name in (("football_data", "Football-Data"), ("fpl", "FPL Core Insights")):
        hours = (now - pd.Timestamp(meta[f"{key}_downloaded_at_utc"])).total_seconds() / 3600
        ages[name] = hours
        if hours > limit:
            warnings.append(f"{name} data is {hours / 24:.1f} days old, so results may be missing.")
    overdue = overdue_fixtures(fixtures, now)
    if len(overdue):
        names = ", ".join(overdue["home_team"] + " v " + overdue["away_team"])
        warnings.append(f"No result yet for {names}: postponed, or not published.")
    path = PREDICTIONS_DIR / "last_refresh.json"
    last = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if last and last["status"] == "failed":
        warnings.append(
            f"The last refresh ({last['started_at_utc'][:16].replace('T', ' ')} UTC) failed. "
            "These are the last good data."
        )
    return {"age_hours": ages, "warnings": warnings, "last_refresh": last}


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
    """Every match's last pre-kickoff forecast per model, joined to its result.

    A match can be forecast more than once as new results arrive or it is
    postponed. Only the final forecast before the ACTUAL kickoff counts here.
    This is a display rule: the registered forward test does not use the log.
    """
    log = load_records()
    if log.empty:
        return pd.DataFrame()
    columns = [c for c in ("match_id", "target", "kickoff_utc") if c in matches]
    played_matches = matches[columns].rename(
        columns={"target": "outcome", "kickoff_utc": "actual_kickoff_utc"}
    )
    out = log.merge(played_matches, on="match_id", how="left")
    if "actual_kickoff_utc" in out:
        late = pd.to_datetime(out["predicted_at_utc"], utc=True) >= out["actual_kickoff_utc"]
        out = out[~late]
    out = (
        out.sort_values("predicted_at_utc", kind="stable")
        .drop_duplicates(["match_id", "model"], keep="last")
        .reset_index(drop=True)
    )
    played = out["outcome"].notna()
    probs = out[["p_away", "p_draw", "p_home"]].to_numpy()
    idx = out.loc[played, "outcome"].astype(int).to_numpy()
    out["log_loss"] = np.nan
    out.loc[played, "log_loss"] = -np.log(probs[played.to_numpy(), idx])
    out["result"] = out["outcome"].map({0: "Away win", 1: "Draw", 2: "Home win"})
    return out
