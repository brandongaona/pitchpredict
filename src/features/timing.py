"""Point-in-time rules: when a match is predicted, and when its result is known.

Two timestamps (both UTC) drive all leakage protection:

* ``cutoff_utc`` (per target match): the moment we predict. Features may
  only use results that were known at or before this moment.
    - kickoff known  -> the kickoff time
    - date only      -> 00:00 on the match date, so no result from that same
                        date can be used (same-day fixtures are simultaneous)
    - a ``prediction_cutoff_utc`` column, when given, moves it earlier
      (e.g. predicting two days in advance).

* ``available_at_utc`` (per completed match): when its result became known.
    - kickoff known  -> kickoff + ``match_duration_minutes``
    - date only      -> 00:00 on the following day

A result can be used for a target iff ``available_at_utc <= cutoff_utc``.
A match never uses its own result, because ``available_at_utc`` is always
later than its own ``cutoff_utc``.
"""

from __future__ import annotations

import pandas as pd

from src.config import load_config


def _date_midnight_utc(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["match_date"]).dt.normalize().dt.tz_localize("UTC")


def cutoff_utc(df: pd.DataFrame) -> pd.Series:
    """Prediction cutoff for each target row."""
    cutoff = df["kickoff_utc"].where(df["kickoff_utc"].notna(), _date_midnight_utc(df))
    if "prediction_cutoff_utc" in df:
        override = pd.to_datetime(df["prediction_cutoff_utc"], utc=True)
        earlier = override.notna() & (override < cutoff)
        later = override.notna() & (override > cutoff)
        if later.any():
            raise ValueError("prediction_cutoff_utc must not be after kickoff")
        cutoff = cutoff.where(~earlier, override)
    return cutoff


def available_at_utc(df: pd.DataFrame) -> pd.Series:
    """When each completed match's result became known."""
    minutes = load_config()["features"]["match_duration_minutes"]
    after_kickoff = df["kickoff_utc"] + pd.Timedelta(minutes=minutes)
    next_day = _date_midnight_utc(df) + pd.Timedelta(days=1)
    return after_kickoff.where(df["kickoff_utc"].notna(), next_day)
