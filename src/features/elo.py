"""Elo team-strength ratings, computed chronologically.

Expected score of the home team (win = 1, draw = 0.5, loss = 0):

    E_home = 1 / (1 + 10 ** (-(R_home + HFA - R_away) / 400))

After a match with actual home score S, both ratings move by the same amount
in opposite directions (so the league's total rating is conserved):

    delta = K * G * (S - E_home);   R_home += delta;   R_away -= delta

G is an optional goal-difference multiplier (World Football Elo):
G = 1 for a 0-1 goal margin, 1.5 for 2 goals, (11 + margin) / 8 for 3+.

Season transitions:
* every rating can be pulled toward the league mean by ``season_regression``;
* promoted clubs start at the average rating of the clubs relegated the
  season before (they replace them, so the league total is unchanged).
  In the very first season every club starts at ``initial_rating``.

Snapshots are taken before the match is absorbed, so they are pre-match.
"""

from __future__ import annotations

from typing import Any

from src.config import load_config


def expected_home_score(r_home: float, r_away: float, home_advantage: float) -> float:
    """Elo expected score for the home team."""
    return 1.0 / (1.0 + 10.0 ** (-(r_home + home_advantage - r_away) / 400.0))


def goal_diff_multiplier(margin: int) -> float:
    """World Football Elo margin-of-victory multiplier."""
    margin = abs(margin)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11.0 + margin) / 8.0


class EloProcessor:
    """Maintains Elo ratings; snapshots are pre-match ratings."""

    def __init__(self, params: dict | None = None) -> None:
        cfg = dict(load_config()["features"]["elo"])
        cfg.update(params or {})
        self.initial = float(cfg["initial_rating"])
        self.k = float(cfg["k_factor"])
        self.hfa = float(cfg["home_advantage"])
        self.use_gd = bool(cfg["goal_diff_multiplier"])
        self.regression = float(cfg["season_regression"])
        self.ratings: dict[str, float] = {}
        self.season_teams: set[str] = set()

    def start_season(self, season: str, teams: set[str]) -> None:
        if not self.season_teams:
            self.ratings = {team: self.initial for team in teams}
        else:
            previous = self.season_teams
            mean = sum(self.ratings[t] for t in previous) / len(previous)
            relegated = previous - teams
            promoted = teams - previous
            if relegated:
                promoted_rating = sum(self.ratings[t] for t in relegated) / len(relegated)
            else:
                promoted_rating = self.initial
            for team in teams & previous:
                self.ratings[team] = mean + (1 - self.regression) * (self.ratings[team] - mean)
            for team in promoted:
                self.ratings[team] = promoted_rating
        self.season_teams = set(teams)

    def update(self, match: Any) -> None:
        home, away = match.home_team, match.away_team
        hg, ag = int(match.home_goals), int(match.away_goals)
        expected = expected_home_score(self.ratings[home], self.ratings[away], self.hfa)
        actual = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        multiplier = goal_diff_multiplier(hg - ag) if self.use_gd else 1.0
        delta = self.k * multiplier * (actual - expected)
        self.ratings[home] += delta
        self.ratings[away] -= delta

    def snapshot(self, target: Any) -> dict[str, float]:
        r_home = self.ratings[target["home_team"]]
        r_away = self.ratings[target["away_team"]]
        return {
            "home_elo": r_home,
            "away_elo": r_away,
            "elo_diff": r_home - r_away,
            "elo_home_expected_score": expected_home_score(r_home, r_away, self.hfa),
        }
