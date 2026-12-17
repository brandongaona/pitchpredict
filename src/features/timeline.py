"""Chronological timeline engine.

The engine replays history exactly as it would have unfolded in real time:

    for each target match, in order of cutoff_utc:
        1. feed every completed match whose result was known by the cutoff
           (available_at_utc <= cutoff_utc) into each processor's ``update``
        2. if a new season starts, call each processor's ``start_season``
        3. record each processor's ``snapshot`` as the target's features

Because a processor only ever sees results that passed the time check in
step 1, it is impossible for a feature to depend on the target match itself,
on a simultaneous match, or on anything later. Training rows and upcoming
fixtures go through the very same loop, so training and inference features
are computed identically.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd

from src.features.timing import available_at_utc, cutoff_utc


class Processor(Protocol):
    """Interface every feature processor implements."""

    def start_season(self, season: str, teams: set[str]) -> None:
        """Called once before the first target of each season."""

    def update(self, match: Any) -> None:
        """Absorb one completed match (a row from ``itertuples``)."""

    def snapshot(self, target: Any) -> dict[str, float]:
        """Features for one target, using only what has been absorbed."""


def run_timeline(
    targets: pd.DataFrame,
    history: pd.DataFrame,
    processors: list[Processor],
) -> pd.DataFrame:
    """Compute features for every row of ``targets``.

    Args:
        targets: matches to compute features for (completed and/or
            scheduled). Needs match_id, season, match_date, kickoff_utc,
            home_team, away_team.
        history: completed matches whose results may be used.
        processors: feature processors, called in order.

    Returns:
        One row per target, indexed like ``targets``, with ``cutoff_utc``
        and every processor's features.
    """
    targets = targets.assign(cutoff_utc=cutoff_utc(targets))
    history = history.assign(available_at_utc=available_at_utc(history))

    order = targets.sort_values(["cutoff_utc", "match_id"]).index
    hist = history.sort_values(["available_at_utc", "match_id"])
    hist_rows = list(hist.itertuples(index=False))
    hist_times = hist["available_at_utc"].tolist()

    season_teams = {
        season: set(group["home_team"]) | set(group["away_team"])
        for season, group in pd.concat([targets, history]).groupby("season")
    }
    seasons_in_order = sorted(season_teams)

    records: dict[Any, dict[str, float]] = {}
    pointer = 0
    entered = -1  # index into seasons_in_order of the active season

    def enter_season(season: str, what: str) -> None:
        nonlocal entered
        position = seasons_in_order.index(season)
        if position < entered:
            raise ValueError(f"{what} belongs to {season}, but a later season already started")
        for i in range(entered + 1, position + 1):
            for processor in processors:
                processor.start_season(seasons_in_order[i], season_teams[seasons_in_order[i]])
        entered = max(entered, position)

    for idx in order:
        target = targets.loc[idx]
        cutoff = target["cutoff_utc"]
        while pointer < len(hist_rows) and hist_times[pointer] <= cutoff:
            match = hist_rows[pointer]
            enter_season(match.season, f"history match {match.match_id}")
            for processor in processors:
                processor.update(match)
            pointer += 1

        enter_season(target["season"], f"target {target['match_id']}")

        row: dict[str, float] = {"cutoff_utc": cutoff}
        for processor in processors:
            row.update(processor.snapshot(target))
        records[idx] = row

    return pd.DataFrame.from_dict(records, orient="index").loc[targets.index]
