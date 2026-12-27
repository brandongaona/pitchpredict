"""Model-ready data: feature table, chronological splits, feature selection."""

from __future__ import annotations

import json

import pandas as pd

from src.config import load_config, project_path
from src.features.build import assert_features_current, feature_columns
from src.features.feature_sets import CORE_GROUPS, assert_no_forbidden, select_features

CLASSES = [0, 1, 2]  # 0 = away win, 1 = draw, 2 = home win
CLASS_NAMES = ["away_win", "draw", "home_win"]

# Columns joined from matches.parquet. Goals are Poisson TARGETS, odds are the
# market BENCHMARK, gameweek is for splitting: none of them is ever a feature.
EXTRA_COLUMNS = [
    "home_goals",
    "away_goals",
    "gameweek",
    "odds_avg_home",
    "odds_avg_draw",
    "odds_avg_away",
]


def load_model_table() -> pd.DataFrame:
    """Completed-match features plus targets, goals, gameweek and odds."""
    assert_features_current()
    processed = project_path("processed")
    features = pd.read_parquet(processed / "features_matches.parquet")
    matches = pd.read_parquet(processed / "matches.parquet")
    extra = matches.set_index("match_id")[EXTRA_COLUMNS]
    table = features.join(extra, on="match_id")
    if table["target"].isna().any():
        raise ValueError("Completed matches must all have a target")
    table["target"] = table["target"].astype(int)
    return table.sort_values(["cutoff_utc", "match_id"]).reset_index(drop=True)


def data_timestamp() -> str:
    """Build time of the feature table (for model metadata)."""
    schema = json.loads((project_path("processed") / "feature_schema.json").read_text())
    return schema["built_at_utc"]


def seasons_between(df: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Rows whose season starts in [first, last]."""
    return df[df["season_start_year"].between(first, last)]


def core_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train / validation / test frames from ``models.core_split``."""
    split = load_config()["models"]["core_split"]
    return {name: seasons_between(df, *split[name]) for name in ("train", "validation", "test")}


def expanding_folds(df: pd.DataFrame) -> list[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Expanding-window folds: train on 2011..s-1, validate on season s.

    Data is never shuffled: every validation season is strictly later than
    all of its training seasons.
    """
    cfg = load_config()["models"]
    first_train = cfg["core_split"]["train"][0]
    folds = []
    for season in cfg["cv_validation_seasons"]:
        train = seasons_between(df, first_train, season - 1)
        valid = df[df["season_start_year"] == season]
        folds.append((season, train, valid))
    return folds


def core_feature_list(df: pd.DataFrame) -> list[str]:
    """Core features: available in every season, never odds or outcomes."""
    cols = select_features(feature_columns(df), CORE_GROUPS)
    cols = [c for c in cols if c not in EXTRA_COLUMNS]
    assert_no_forbidden(cols)
    return cols
