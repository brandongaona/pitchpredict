"""Shared synthetic league used by the feature tests.

Two seasons of a 6-team double round robin:
* season 1 (2030-2031): dates only (no kickoff times), teams A-F;
* season 2 (2031-2032): kickoff times; F is relegated and G promoted.
  Each round has one 11:30 UTC match and two simultaneous 14:00 UTC matches.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import requests

from src.data.merge import RESULT_TO_TARGET, make_match_id, result_from_goals


def round_robin(teams: list[str]) -> list[list[tuple[str, str]]]:
    """Circle-method double round robin: list of rounds of (home, away)."""
    teams = list(teams)
    n = len(teams)
    rounds = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        rounds.append([(h, a) if r % 2 == 0 else (a, h) for h, a in pairs])
        teams = [teams[0], teams[-1], *teams[1:-1]]
    return rounds + [[(a, h) for h, a in rnd] for rnd in rounds]


def make_league(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    seasons = [
        ("2030-2031", pd.Timestamp("2030-08-10"), list("ABCDEF"), False),
        ("2031-2032", pd.Timestamp("2031-08-09"), list("ABCDEG"), True),
    ]
    for season, start, teams, timed in seasons:
        for r, rnd in enumerate(round_robin(teams)):
            date = start + pd.Timedelta(weeks=r)
            for slot, (home, away) in enumerate(rnd):
                kickoff = (
                    (
                        date + pd.Timedelta(hours=11, minutes=30)
                        if slot == 0
                        else date + pd.Timedelta(hours=14)
                    ).tz_localize("UTC")
                    if timed
                    else pd.NaT
                )
                hg, ag = rng.poisson(1.5), rng.poisson(1.1)
                rows.append(
                    {
                        "season": season,
                        "season_start_year": int(season[:4]),
                        "match_date": date,
                        "kickoff_utc": kickoff,
                        "home_team": home,
                        "away_team": away,
                        "home_goals": hg,
                        "away_goals": ag,
                        "home_shots": hg * 3 + rng.integers(5, 12),
                        "away_shots": ag * 3 + rng.integers(4, 10),
                        "home_shots_on_target": hg + rng.integers(1, 4),
                        "away_shots_on_target": ag + rng.integers(1, 4),
                        "home_corners": rng.integers(2, 9),
                        "away_corners": rng.integers(1, 7),
                        "home_xg": hg * 0.8 + rng.random() if timed else np.nan,
                        "away_xg": ag * 0.8 + rng.random() if timed else np.nan,
                        "home_possession": 55.0 if timed else np.nan,
                        "away_possession": 45.0 if timed else np.nan,
                    }
                )
    df = pd.DataFrame(rows)
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    for col in ["home_goals", "away_goals"]:
        df[col] = df[col].astype("Int64")
    df["result"] = result_from_goals(df["home_goals"], df["away_goals"])
    df["target"] = df["result"].map(RESULT_TO_TARGET).astype("Int64")
    df["match_id"] = make_match_id(df["season"], df["home_team"], df["away_team"])
    df["status"] = "completed"
    return df


@pytest.fixture
def league() -> pd.DataFrame:
    return make_league()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests must be deterministic: any real HTTP request fails the test."""

    def blocked(self, method, url, **kwargs):
        raise RuntimeError(f"Tests must not use the network ({method} {url})")

    monkeypatch.setattr(requests.Session, "request", blocked)
