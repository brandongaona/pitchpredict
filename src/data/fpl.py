"""Load and standardize FPL Core Insights Premier League match files.

Coverage: 2024/25 onwards only. The file layout differs by season (one
season-wide file for 2024/25, one file per gameweek afterwards) and later
seasons add columns, so only columns present in a season are used and
anything absent becomes NA (never zero).

Match files reference clubs by FPL team ``code``. Each season's teams.csv is
checked against ``src.data.teams.FPL_CODE_TO_TEAM`` before mapping.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import load_config
from src.data.download import fpl_match_files, fpl_raw_path
from src.data.teams import fpl_code_to_team, validate_fpl_teams_file

logger = logging.getLogger(__name__)

# FPL per-side stat suffix -> standardized suffix. Each becomes
# ``home_<name>`` and ``away_<name>`` in the output.
ADVANCED_STATS: dict[str, str] = {
    "possession": "possession",
    "expected_goals_xg": "xg",
    "non_penalty_xg": "npxg",
    "xg_open_play": "xg_open_play",
    "xg_set_play": "xg_set_play",
    "xg_on_target_xgot": "xgot",
    "big_chances": "big_chances",
    "big_chances_missed": "big_chances_missed",
    "shots_inside_box": "shots_inside_box",
    "shots_outside_box": "shots_outside_box",
    "blocked_shots": "blocked_shots",
    "hit_woodwork": "hit_woodwork",
    "touches_in_opposition_box": "touches_in_opposition_box",
    "passes": "passes",
    "accurate_passes": "accurate_passes",
    "accurate_passes_pct": "pass_accuracy_pct",
    "accurate_long_balls": "accurate_long_balls",
    "accurate_long_balls_pct": "long_ball_accuracy_pct",
    "accurate_crosses": "accurate_crosses",
    "accurate_crosses_pct": "cross_accuracy_pct",
    "offsides": "offsides",
    "tackles_won": "tackles_won",
    "tackles_won_pct": "tackles_won_pct",
    "interceptions": "interceptions",
    "blocks": "blocks",
    "clearances": "clearances",
    "keeper_saves": "keeper_saves",
    "duels_won": "duels_won",
    "aerial_duels_won": "aerial_duels_won",
    "aerial_duels_won_pct": "aerial_duel_success_pct",
}

# Columns that must be present for any season to be usable.
REQUIRED_COLUMNS = {
    "gameweek",
    "kickoff_time",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "finished",
}


def advanced_stat_columns() -> list[str]:
    """Standardized names of every FPL advanced stat column."""
    return [f"{side}_{name}" for name in ADVANCED_STATS.values() for side in ("home", "away")]


def read_raw_season(season: str) -> pd.DataFrame:
    """Concatenate every raw match file of one FPL season."""
    frames = []
    for relative in fpl_match_files(season):
        path = fpl_raw_path(season, relative)
        if not path.exists():
            logger.warning("FPL %s: missing %s", season, relative)
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"FPL {season}: missing required columns {sorted(missing)}")
    if "tournament" in raw:
        raw = raw[raw["tournament"] == "prem"]
    return raw


def _validate_teams(season: str) -> None:
    teams_rel = load_config()["fpl_core_insights"]["seasons"][season]["teams"]
    path = fpl_raw_path(season, teams_rel)
    if path.exists():
        validate_fpl_teams_file(pd.read_csv(path))
    else:
        logger.warning("FPL %s: teams file missing; code mapping not validated", season)


def _blank_all_zero_stats(out: pd.DataFrame) -> pd.DataFrame:
    """Treat a match whose advanced stats are all zero as missing, not zero.

    Real matches always have possession summing to ~100 and some passes, so
    an all-zero row is a placeholder from the source.
    """
    stat_cols = [c for c in advanced_stat_columns() if c in out]
    values = out[stat_cols].apply(pd.to_numeric, errors="coerce")
    all_zero = values.fillna(0).eq(0).all(axis=1) & values.notna().any(axis=1)
    if all_zero.any():
        logger.warning("FPL: %d matches with all-zero stats set to NA", int(all_zero.sum()))
        out.loc[all_zero, stat_cols] = pd.NA
    return out


def standardize_season(raw: pd.DataFrame, season: str) -> pd.DataFrame:
    """Convert one raw FPL season to the standardized FPL schema."""
    out = pd.DataFrame(index=raw.index)
    out["season"] = season
    out["season_start_year"] = int(season[:4])
    out["gameweek"] = pd.to_numeric(raw["gameweek"], errors="coerce").astype("Int64")
    # Naive timestamps in these files are UTC; utc=True localizes them.
    out["kickoff_utc"] = pd.to_datetime(raw["kickoff_time"], utc=True, format="ISO8601")
    out["home_team"] = fpl_code_to_team(raw["home_team"])
    out["away_team"] = fpl_code_to_team(raw["away_team"])
    out["finished"] = raw["finished"].astype("boolean")
    out["home_goals"] = pd.to_numeric(raw["home_score"], errors="coerce").astype("Int64")
    out["away_goals"] = pd.to_numeric(raw["away_score"], errors="coerce").astype("Int64")
    out["fpl_match_id"] = raw.get("match_id")
    # FPL/ClubElo ratings: kept for comparison only. Whether they are pre- or
    # post-match is not documented, so they are NOT safe model features.
    out["fpl_home_elo"] = pd.to_numeric(raw.get("home_team_elo"), errors="coerce")
    out["fpl_away_elo"] = pd.to_numeric(raw.get("away_team_elo"), errors="coerce")
    for source, name in ADVANCED_STATS.items():
        for side in ("home", "away"):
            col = f"{side}_{source}"
            values = raw[col] if col in raw else pd.Series(pd.NA, index=raw.index)
            out[f"{side}_{name}"] = pd.to_numeric(values, errors="coerce").astype("Float64")

    # Unfinished fixtures must not carry any outcome or stats.
    not_finished = ~out["finished"].fillna(False)
    outcome_cols = ["home_goals", "away_goals", *advanced_stat_columns()]
    out.loc[not_finished, outcome_cols] = pd.NA
    return _blank_all_zero_stats(out).reset_index(drop=True)


def load_fpl() -> pd.DataFrame:
    """Load and standardize every configured FPL season."""
    frames = []
    for season in load_config()["fpl_core_insights"]["seasons"]:
        raw = read_raw_season(season)
        if raw.empty:
            logger.warning("FPL %s: no data", season)
            continue
        _validate_teams(season)
        std = standardize_season(raw, season)
        frames.append(std)
        logger.info(
            "fpl %s: %d fixtures (%d finished)",
            season,
            len(std),
            int(std["finished"].sum()),
        )
    return pd.concat(frames, ignore_index=True)
