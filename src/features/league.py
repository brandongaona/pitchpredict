"""League-level context: standings before the match, head-to-head, season context."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import pandas as pd

from src.config import load_config

NAN = math.nan


class StandingsProcessor:
    """League table as it stood at the cutoff (current season only).

    Ranking follows Premier League tie-breakers: points, goal difference,
    goals scored (then name, only to make the order deterministic). A team
    that has not played yet this season has no position (NaN).
    """

    def __init__(self) -> None:
        self.table: dict[str, dict[str, int]] = {}

    def start_season(self, season: str, teams: set[str]) -> None:
        self.table = {t: {"played": 0, "points": 0, "gd": 0, "gf": 0} for t in teams}

    def update(self, match: Any) -> None:
        hg, ag = int(match.home_goals), int(match.away_goals)
        for team, gf, ga in ((match.home_team, hg, ag), (match.away_team, ag, hg)):
            row = self.table[team]
            row["played"] += 1
            row["points"] += 3 if gf > ga else 1 if gf == ga else 0
            row["gd"] += gf - ga
            row["gf"] += gf

    def _positions(self) -> dict[str, int]:
        ranked = sorted(
            self.table,
            key=lambda t: (-self.table[t]["points"], -self.table[t]["gd"], -self.table[t]["gf"], t),
        )
        return {team: i + 1 for i, team in enumerate(ranked)}

    def snapshot(self, target: Any) -> dict[str, float]:
        positions = self._positions()
        out: dict[str, float] = {}
        for prefix in ("home", "away"):
            team = target[f"{prefix}_team"]
            row = self.table[team]
            played = row["played"]
            out[f"{prefix}_season_played"] = float(played)
            out[f"{prefix}_league_position"] = float(positions[team]) if played else NAN
            out[f"{prefix}_season_ppg"] = row["points"] / played if played else NAN
            out[f"{prefix}_season_gd_per_game"] = row["gd"] / played if played else NAN
        return out


class HeadToHeadProcessor:
    """Previous meetings between the two clubs (either venue), home perspective."""

    def __init__(self, params: dict | None = None) -> None:
        cfg = dict(load_config()["features"])
        cfg.update(params or {})
        self.meetings: dict[frozenset, deque] = defaultdict(
            lambda: deque(maxlen=cfg["h2h_meetings"])
        )

    def start_season(self, season: str, teams: set[str]) -> None:
        """Head-to-head history spans seasons."""

    def update(self, match: Any) -> None:
        key = frozenset((match.home_team, match.away_team))
        self.meetings[key].append((match.home_team, int(match.home_goals), int(match.away_goals)))

    def snapshot(self, target: Any) -> dict[str, float]:
        home = target["home_team"]
        past = self.meetings.get(frozenset((home, target["away_team"])), ())
        n = len(past)
        if not n:
            return {
                "h2h_n": 0.0,
                "h2h_home_win_rate": NAN,
                "h2h_draw_rate": NAN,
                "h2h_home_ppg": NAN,
                "h2h_home_gd_avg": NAN,
            }
        wins = draws = points = gd = 0
        for venue_home, hg, ag in past:
            # Goals from the current home team's point of view.
            gf, ga = (hg, ag) if venue_home == home else (ag, hg)
            wins += gf > ga
            draws += gf == ga
            points += 3 if gf > ga else 1 if gf == ga else 0
            gd += gf - ga
        return {
            "h2h_n": float(n),
            "h2h_home_win_rate": wins / n,
            "h2h_draw_rate": draws / n,
            "h2h_home_ppg": points / n,
            "h2h_home_gd_avg": gd / n,
        }


class SeasonContextProcessor:
    """Promotion status and crowd context, known before the season starts."""

    def __init__(self) -> None:
        cfg = load_config()["features"]["behind_closed_doors"]
        self.bcd_start = pd.Timestamp(cfg["start"])
        self.bcd_end = pd.Timestamp(cfg["end"])
        self.previous: set[str] | None = None
        self.current: set[str] = set()

    def start_season(self, season: str, teams: set[str]) -> None:
        self.previous = self.current or None
        self.current = set(teams)

    def update(self, match: Any) -> None:
        """Nothing depends on results."""

    def snapshot(self, target: Any) -> dict[str, float]:
        date = pd.Timestamp(target["match_date"])
        out = {"no_crowd": float(self.bcd_start <= date <= self.bcd_end)}
        for prefix in ("home", "away"):
            if self.previous is None:  # first season in the data: unknown
                out[f"{prefix}_is_promoted"] = NAN
            else:
                out[f"{prefix}_is_promoted"] = float(target[f"{prefix}_team"] not in self.previous)
        return out
