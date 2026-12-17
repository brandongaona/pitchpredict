"""Reusable data-quality checks for match tables."""

from __future__ import annotations

import pandas as pd

MATCH_KEY = ["season", "home_team", "away_team"]


def find_duplicate_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Return every row involved in a duplicate.

    Two rules catch duplicates:
    * the same (season, home, away) pairing appears twice (in a league season
      each pairing is played exactly once);
    * a team appears in two matches on the same calendar date.
    """
    dup_key = df.duplicated(MATCH_KEY, keep=False)
    dup_team_day = pd.Series(False, index=df.index)
    if "match_date" in df:
        long = pd.concat(
            [
                df[["match_date", "home_team"]].rename(columns={"home_team": "team"}),
                df[["match_date", "away_team"]].rename(columns={"away_team": "team"}),
            ]
        )
        clash = long[long.duplicated(["match_date", "team"], keep=False)].dropna()
        dup_team_day = df.index.isin(clash.index)
    return df[dup_key | dup_team_day]


def season_team_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per-season counts of teams and home/away games per team.

    A complete Premier League season has 20 teams, each with 19 home and 19
    away games (380 matches).
    """
    rows = []
    for season, group in df.groupby("season", sort=True):
        home = group["home_team"].value_counts()
        away = group["away_team"].value_counts()
        teams = set(home.index) | set(away.index)
        rows.append(
            {
                "season": season,
                "matches": len(group),
                "teams": len(teams),
                "min_home_games": int(home.min()),
                "max_home_games": int(home.max()),
                "min_away_games": int(away.min()),
                "max_away_games": int(away.max()),
            }
        )
    return pd.DataFrame(rows)
