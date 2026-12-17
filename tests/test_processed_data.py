"""Checks on the real processed dataset. Skipped until the pipeline has run."""

import pandas as pd
import pytest

from src.config import project_path

MATCHES = project_path("processed") / "matches.parquet"
FIXTURES = project_path("processed") / "fixtures_upcoming.parquet"

pytestmark = pytest.mark.skipif(
    not MATCHES.exists(), reason="run `python -m src.data.pipeline` first"
)


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    return pd.read_parquet(MATCHES)


@pytest.fixture(scope="module")
def fixtures() -> pd.DataFrame:
    return pd.read_parquet(FIXTURES)


def test_match_ids_unique(matches):
    assert matches["match_id"].is_unique


def test_complete_seasons_have_380_matches_and_20_teams(matches):
    for season, group in matches.groupby("season"):
        if season == matches["season"].max():
            continue  # current season is in progress
        assert len(group) == 380, season
        assert group["home_team"].nunique() == 20, season
        assert group["home_team"].value_counts().eq(19).all(), season


def test_targets_valid_and_consistent_with_goals(matches):
    assert set(matches["target"].unique()) <= {0, 1, 2}
    diff = matches["home_goals"] - matches["away_goals"]
    expected = (diff > 0).astype(int) * 2 + (diff == 0).astype(int)
    assert (expected == matches["target"]).all()


def test_no_team_plays_itself(matches):
    assert (matches["home_team"] != matches["away_team"]).all()


def test_fixtures_disjoint_from_matches(matches, fixtures):
    assert not fixtures["match_id"].isin(matches["match_id"]).any()
    assert "target" not in fixtures.columns


def test_fixtures_belong_to_current_season_and_have_kickoffs(fixtures, matches):
    assert fixtures["season"].eq(matches["season"].max()).all()
    assert fixtures["kickoff_utc"].notna().all()


def test_advanced_stats_only_where_source_covers(matches):
    early = matches[matches["season_start_year"] < 2024]
    assert early["home_xg"].isna().all()
    assert not early["has_fpl_stats"].any()
