"""Merge Football-Data (primary) with FPL Core Insights (supplementary).

Join key: (season, home_team, away_team). In a league season each ordered
pairing is played exactly once, so the key is unique and does not depend on
dates, which differ slightly between sources and change on postponement.

Source precedence (see config ``merge.result_precedence``):
* Results, match date, kickoff time and core stats come from Football-Data.
* FPL supplies gameweek and advanced stats (xG, possession, ...), and the
  result of a finished match only if Football-Data does not have it yet.
* Unfinished FPL fixtures not completed in Football-Data are upcoming
  fixtures and are kept in a separate table, never in the training data.

Every disagreement between sources is recorded in a conflicts table.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from src.config import load_config
from src.data.fpl import advanced_stat_columns
from src.data.validation import MATCH_KEY

logger = logging.getLogger(__name__)

RESULT_TO_TARGET = {"A": 0, "D": 1, "H": 2}
TARGET_LABELS = {0: "away_win", 1: "draw", 2: "home_win"}

FPL_EXTRA_COLUMNS = ["gameweek", "fpl_match_id", "fpl_home_elo", "fpl_away_elo"]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def make_match_id(season: pd.Series, home: pd.Series, away: pd.Series) -> pd.Series:
    """Deterministic, human-readable match id, e.g. ``2025-2026_arsenal_chelsea``."""
    return season + "_" + home.map(_slug) + "_" + away.map(_slug)


def result_from_goals(home_goals: pd.Series, away_goals: pd.Series) -> pd.Series:
    """H/D/A from goals; NA when either score is missing."""
    diff = home_goals - away_goals
    result = pd.Series(pd.NA, index=diff.index, dtype="string")
    result[diff > 0] = "H"
    result[diff == 0] = "D"
    result[diff < 0] = "A"
    return result


def _london_date(kickoff_utc: pd.Series) -> pd.Series:
    tz = load_config()["football_data"]["source_timezone"]
    return kickoff_utc.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()


def find_conflicts(merged: pd.DataFrame) -> pd.DataFrame:
    """List disagreements between Football-Data and FPL for matched rows."""
    max_days = load_config()["merge"]["max_date_diff_days"]
    both = merged[merged["_in_fd"] & merged["_in_fpl"]]
    checks = {
        "score_mismatch": both["fpl_finished"].fillna(False)
        & (
            (both["home_goals"] != both["fpl_home_goals"])
            | (both["away_goals"] != both["fpl_away_goals"])
        ).fillna(False),
        "status_mismatch": ~both["fpl_finished"].fillna(False),
        "date_mismatch": (
            (both["match_date"] - _london_date(both["fpl_kickoff_utc"])).abs().dt.days > max_days
        ).fillna(False),
        "kickoff_time_mismatch": (
            both["kickoff_utc"].notna()
            & both["fpl_kickoff_utc"].notna()
            & (both["kickoff_utc"] != both["fpl_kickoff_utc"])
        ),
    }
    frames = []
    for kind, mask in checks.items():
        rows = both.loc[
            mask,
            [
                *MATCH_KEY,
                "match_date",
                "kickoff_utc",
                "fpl_kickoff_utc",
                "home_goals",
                "away_goals",
                "fpl_home_goals",
                "fpl_away_goals",
                "fpl_finished",
            ],
        ].copy()
        rows.insert(0, "conflict", kind)
        frames.append(rows)
    conflicts = pd.concat(frames, ignore_index=True)
    conflicts["resolution"] = conflicts["conflict"].map(
        {
            "score_mismatch": "football_data score kept",
            "status_mismatch": "football_data result kept (FPL says not finished)",
            "date_mismatch": "football_data date kept",
            "kickoff_time_mismatch": "football_data kickoff kept",
        }
    )
    return conflicts


def merge_sources(
    fd: pd.DataFrame, fpl: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merge sources into (completed matches, upcoming fixtures, conflicts)."""
    fpl_renamed = fpl.rename(
        columns={
            "kickoff_utc": "fpl_kickoff_utc",
            "home_goals": "fpl_home_goals",
            "away_goals": "fpl_away_goals",
            "finished": "fpl_finished",
        }
    ).drop(columns=["season_start_year"])
    merged = fd.assign(_in_fd=True).merge(
        fpl_renamed.assign(_in_fpl=True), on=MATCH_KEY, how="outer", validate="one_to_one"
    )
    merged["_in_fd"] = merged["_in_fd"].astype("boolean").fillna(False)
    merged["_in_fpl"] = merged["_in_fpl"].astype("boolean").fillna(False)
    conflicts = find_conflicts(merged)

    # When FPL's score disagrees with Football-Data, FPL most likely captured
    # the match before full time, so its stats are partial: blank them.
    bad_scores = conflicts.loc[conflicts["conflict"] == "score_mismatch", MATCH_KEY]
    if not bad_scores.empty:
        keys = merged.set_index(MATCH_KEY).index
        bad = keys.isin(bad_scores.set_index(MATCH_KEY).index)
        merged.loc[bad, advanced_stat_columns()] = pd.NA
        logger.warning("Blanked FPL stats for %d matches with score conflicts", int(bad.sum()))

    fpl_only = merged["_in_fd"].eq(False)
    fpl_done = merged["fpl_finished"].fillna(False).astype(bool)

    # FPL-only finished matches: Football-Data has not published them yet.
    fill = fpl_only & fpl_done
    merged.loc[fill, "home_goals"] = merged.loc[fill, "fpl_home_goals"]
    merged.loc[fill, "away_goals"] = merged.loc[fill, "fpl_away_goals"]
    merged.loc[fill, "result"] = result_from_goals(
        merged.loc[fill, "home_goals"], merged.loc[fill, "away_goals"]
    )
    merged.loc[fill, "result_source"] = "fpl_core_insights"

    # Kickoff/date: Football-Data first, FPL fills gaps.
    merged["kickoff_utc"] = merged["kickoff_utc"].fillna(merged["fpl_kickoff_utc"])
    merged["match_date"] = merged["match_date"].fillna(_london_date(merged["fpl_kickoff_utc"]))
    merged["kickoff_time_known"] = merged["kickoff_utc"].notna()
    merged["season_start_year"] = merged["season"].str[:4].astype(int)
    merged["match_id"] = make_match_id(merged["season"], merged["home_team"], merged["away_team"])
    merged["has_fpl_stats"] = merged[["home_xg", "away_xg"]].notna().all(axis=1)

    completed_mask = merged["result"].notna()
    completed = merged[completed_mask].copy()
    completed["target"] = completed["result"].map(RESULT_TO_TARGET).astype("Int64")
    completed["status"] = "completed"

    fixtures = merged[~completed_mask & merged["_in_fpl"]].copy()
    fixtures["status"] = "scheduled"
    # Strip any outcome columns from fixtures: they must not exist pre-match.
    outcome_cols = [
        c
        for c in fd.columns
        if c not in {*MATCH_KEY, "season_start_year", "match_date", "kickoff_utc"}
    ]
    fixtures = fixtures.drop(columns=[c for c in outcome_cols if c in fixtures])

    match_cols = [
        "match_id",
        "season",
        "season_start_year",
        "gameweek",
        "match_date",
        "kickoff_utc",
        "kickoff_time_known",
        "home_team",
        "away_team",
        "status",
        "home_goals",
        "away_goals",
        "result",
        "target",
        "result_source",
        *[
            c
            for c in fd.columns
            if c
            not in {
                *MATCH_KEY,
                "season_start_year",
                "match_date",
                "kickoff_utc",
                "home_goals",
                "away_goals",
                "result",
                "result_source",
            }
        ],
        "has_fpl_stats",
        "fpl_match_id",
        "fpl_home_elo",
        "fpl_away_elo",
        *advanced_stat_columns(),
    ]
    fixture_cols = [
        "match_id",
        "season",
        "season_start_year",
        "gameweek",
        "match_date",
        "kickoff_utc",
        "kickoff_time_known",
        "home_team",
        "away_team",
        "status",
        "fpl_match_id",
    ]
    # Sort chronologically: by date first (kickoff time is missing pre-2019).
    completed = (
        completed[match_cols]
        .sort_values(["match_date", "kickoff_utc", "match_id"])
        .reset_index(drop=True)
    )
    fixtures = (
        fixtures[fixture_cols].sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    )

    logger.info(
        "merged: %d completed (%d from FPL only), %d upcoming fixtures, %d conflicts",
        len(completed),
        int(fill.sum()),
        len(fixtures),
        len(conflicts),
    )
    return completed, fixtures, conflicts
