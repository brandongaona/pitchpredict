"""Optional Kaggle dataset, used only to cross-check Football-Data results.

The Kaggle dataset (marcohuiii, 2000/01 to May 2025) is a reprocessed subset
of Football-Data.co.uk, so it adds no new matches. It is useful as an
independent check of the primary source's scores.
"""

from __future__ import annotations

import logging
import zipfile

import pandas as pd

from src.config import load_config
from src.data.download import kaggle_path
from src.data.teams import normalize_team_series
from src.data.validation import MATCH_KEY

logger = logging.getLogger(__name__)


def load_kaggle() -> pd.DataFrame | None:
    """Load Kaggle results in the standardized key schema, or None if absent."""
    path = kaggle_path()
    if not path.exists():
        logger.info("Kaggle archive not present; skipping cross-check")
        return None
    filename = load_config()["kaggle"]["filename"]
    with zipfile.ZipFile(path) as archive:
        with archive.open(filename) as fh:
            raw = pd.read_csv(fh)
    # "2010/11" -> "2010-2011"
    start = raw["Season"].str[:4].astype(int)
    return pd.DataFrame(
        {
            "season": start.astype(str) + "-" + (start + 1).astype(str),
            "match_date": pd.to_datetime(raw["MatchDate"], format="%Y-%m-%d"),
            "home_team": normalize_team_series(raw["HomeTeam"]),
            "away_team": normalize_team_series(raw["AwayTeam"]),
            "kaggle_home_goals": raw["FullTimeHomeGoals"].astype("Int64"),
            "kaggle_away_goals": raw["FullTimeAwayGoals"].astype("Int64"),
        }
    )


def cross_check(matches: pd.DataFrame, kaggle: pd.DataFrame) -> pd.DataFrame:
    """Compare scores and dates for matches present in both datasets."""
    joined = matches[[*MATCH_KEY, "match_date", "home_goals", "away_goals"]].merge(
        kaggle, on=MATCH_KEY, how="inner", suffixes=("", "_kaggle")
    )
    joined["score_agrees"] = (
        (joined["home_goals"] == joined["kaggle_home_goals"])
        & (joined["away_goals"] == joined["kaggle_away_goals"])
    )
    joined["date_agrees"] = joined["match_date"] == joined["match_date_kaggle"]
    return joined
