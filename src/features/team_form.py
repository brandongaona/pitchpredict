"""Per-team rolling features: form, goals, shots, venue, advanced stats, rest.

Each completed match produces one record per team (its own perspective:
goals for/against, points, ...). Records are kept in fixed-length queues,
so a snapshot summarises the team's last N *absorbed* matches. Windows span
season boundaries. With no history every feature is NaN (never 0) and the
``*_n_*`` count features say how much history a value is based on.

Ratios are ratios of sums over the window (e.g. conversion = total goals /
total shots), not means of per-match ratios, which would overweight
low-shot matches.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import pandas as pd

from src.config import load_config

NAN = math.nan

# (feature name, home column, away column): stored as <name>_for / <name>_against
CORE_FOR_AGAINST = [
    ("shots", "home_shots", "away_shots"),
    ("sot", "home_shots_on_target", "away_shots_on_target"),
    ("corners", "home_corners", "away_corners"),
]
ADVANCED_FOR_AGAINST = [
    ("xg", "home_xg", "away_xg"),
    ("npxg", "home_npxg", "away_npxg"),
    ("set_piece_xg", "home_xg_set_play", "away_xg_set_play"),
    ("big_chances", "home_big_chances", "away_big_chances"),
]
# Team's own per-match value (no "against" side).
ADVANCED_OWN = [
    "possession",
    "pass_accuracy_pct",
    "cross_accuracy_pct",
    "long_ball_accuracy_pct",
    "accurate_long_balls",
    "tackles_won",
    "interceptions",
    "blocks",
    "clearances",
    "aerial_duel_success_pct",
]


def _num(value: Any) -> float:
    """Convert a possibly-missing value to float (NA -> NaN)."""
    return NAN if value is None or pd.isna(value) else float(value)


def _mean(values: list[float]) -> float:
    clean = [v for v in values if not math.isnan(v)]
    return sum(clean) / len(clean) if clean else NAN


def _ratio(numer: list[float], denom: list[float]) -> float:
    pairs = [(n, d) for n, d in zip(numer, denom) if not (math.isnan(n) or math.isnan(d))]
    total = sum(d for _, d in pairs)
    return sum(n for n, _ in pairs) / total if total > 0 else NAN


def team_records(match: Any) -> tuple[dict, dict]:
    """Build the (home, away) per-team records of one completed match."""
    hg, ag = int(match.home_goals), int(match.away_goals)
    date = pd.Timestamp(match.match_date)
    records = []
    for side, _, gf, ga in (("home", "away", hg, ag), ("away", "home", ag, hg)):
        rec = {
            "date": date,
            "is_home": side == "home",
            "gf": gf,
            "ga": ga,
            "points": 3 if gf > ga else 1 if gf == ga else 0,
            "win": float(gf > ga),
            "draw": float(gf == ga),
            "loss": float(gf < ga),
        }
        for name, home_col, away_col in CORE_FOR_AGAINST + ADVANCED_FOR_AGAINST:
            own, opp = (home_col, away_col) if side == "home" else (away_col, home_col)
            rec[f"{name}_for"] = _num(getattr(match, own, NAN))
            rec[f"{name}_against"] = _num(getattr(match, opp, NAN))
        for name in ADVANCED_OWN:
            rec[name] = _num(getattr(match, f"{side}_{name}", NAN))
        records.append(rec)
    return records[0], records[1]


class TeamFormProcessor:
    """Rolling team features; prefixes ``home_`` / ``away_`` on output."""

    def __init__(self, params: dict | None = None) -> None:
        cfg = dict(load_config()["features"])
        cfg.update(params or {})
        self.form_windows: list[int] = list(cfg["form_windows"])
        self.stats_window: int = cfg["stats_window"]
        self.venue_window: int = cfg["venue_window"]
        self.enhanced_window: int = cfg["enhanced_window"]
        self.halflife: float = cfg["weighted_form_halflife"]
        self.congestion_days: int = cfg["congestion_days"]
        self.rest_cap: int = cfg["rest_days_cap"]
        max_window = max(*self.form_windows, self.stats_window)
        self.history: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_window))
        self.venue: dict[tuple[str, bool], deque] = defaultdict(
            lambda: deque(maxlen=self.venue_window)
        )
        self.advanced: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.enhanced_window))
        self.unbeaten: dict[str, int] = {}

    def start_season(self, season: str, teams: set[str]) -> None:
        """Windows deliberately span seasons; nothing to reset."""

    def update(self, match: Any) -> None:
        for team, rec in zip((match.home_team, match.away_team), team_records(match)):
            self.history[team].append(rec)
            self.venue[(team, rec["is_home"])].append(rec)
            if not math.isnan(rec["xg_for"]):
                self.advanced[team].append(rec)
            self.unbeaten[team] = 0 if rec["loss"] else self.unbeaten.get(team, 0) + 1

    # ------------------------------------------------------------------ #
    def _form(self, recs: list[dict]) -> dict[str, float]:
        out: dict[str, float] = {}
        for w in self.form_windows:
            last = recs[-w:]
            n = len(last)
            out[f"n_last{w}"] = float(n)
            for key, col in (
                ("ppg", "points"),
                ("win_rate", "win"),
                ("draw_rate", "draw"),
                ("loss_rate", "loss"),
                ("gf_avg", "gf"),
                ("ga_avg", "ga"),
            ):
                out[f"{key}_last{w}"] = sum(r[col] for r in last) / n if n else NAN
            out[f"gd_avg_last{w}"] = out[f"gf_avg_last{w}"] - out[f"ga_avg_last{w}"] if n else NAN
        # Exponentially weighted points per game: weight 0.5 ** (age / halflife).
        if recs:
            weights = [0.5 ** (age / self.halflife) for age in range(len(recs))][::-1]
            out["weighted_ppg"] = sum(w * r["points"] for w, r in zip(weights, recs)) / sum(weights)
        else:
            out["weighted_ppg"] = NAN
        return out

    def _stats(self, recs: list[dict]) -> dict[str, float]:
        last = recs[-self.stats_window :]
        out = {}
        for name, _, _ in CORE_FOR_AGAINST:
            out[f"{name}_for_avg"] = _mean([r[f"{name}_for"] for r in last])
            out[f"{name}_against_avg"] = _mean([r[f"{name}_against"] for r in last])
        gf = [float(r["gf"]) for r in last]
        ga = [float(r["ga"]) for r in last]
        out["shot_conversion"] = _ratio(gf, [r["shots_for"] for r in last])
        out["shot_accuracy"] = _ratio([r["sot_for"] for r in last], [r["shots_for"] for r in last])
        out["sot_conceded_conversion"] = _ratio(ga, [r["sot_against"] for r in last])
        out["clean_sheet_rate"] = _mean([float(g == 0) for g in ga]) if last else NAN
        return out

    def _venue(self, team: str, is_home: bool) -> dict[str, float]:
        recs = list(self.venue[(team, is_home)])
        n = len(recs)
        return {
            "venue_n": float(n),
            "venue_ppg": sum(r["points"] for r in recs) / n if n else NAN,
            "venue_win_rate": sum(r["win"] for r in recs) / n if n else NAN,
            "venue_gf_avg": sum(r["gf"] for r in recs) / n if n else NAN,
            "venue_ga_avg": sum(r["ga"] for r in recs) / n if n else NAN,
        }

    def _advanced(self, team: str) -> dict[str, float]:
        recs = list(self.advanced[team])
        out = {"adv_n": float(len(recs))}
        for name, _, _ in ADVANCED_FOR_AGAINST:
            out[f"{name}_for_avg"] = _mean([r[f"{name}_for"] for r in recs])
            out[f"{name}_against_avg"] = _mean([r[f"{name}_against"] for r in recs])
        for name in ADVANCED_OWN:
            out[f"{name}_avg"] = _mean([r[name] for r in recs])
        # Goals minus xG: positive = scoring more than chance quality implies.
        out["finishing_overperformance"] = _mean([r["gf"] - r["xg_for"] for r in recs])
        out["goals_conceded_vs_xga"] = _mean([r["ga"] - r["xg_against"] for r in recs])
        return out

    def _rest(self, recs: list[dict], target_date: pd.Timestamp) -> dict[str, float]:
        if not recs:
            return {"days_since_last_match": NAN, "matches_last_window_days": NAN}
        gaps = [(target_date - r["date"]).days for r in recs]
        return {
            "days_since_last_match": float(min(gaps[-1], self.rest_cap)),
            "matches_last_window_days": float(sum(g <= self.congestion_days for g in gaps)),
        }

    def snapshot(self, target: Any) -> dict[str, float]:
        target_date = pd.Timestamp(target["match_date"])
        out: dict[str, float] = {}
        for prefix, team, is_home in (
            ("home", target["home_team"], True),
            ("away", target["away_team"], False),
        ):
            recs = list(self.history[team])
            features = {
                **self._form(recs),
                "unbeaten_streak": float(self.unbeaten[team]) if team in self.unbeaten else NAN,
                **self._stats(recs),
                **self._venue(team, is_home),
                **self._advanced(team),
                **self._rest(recs, target_date),
            }
            out.update({f"{prefix}_{k}": v for k, v in features.items()})
        return out
