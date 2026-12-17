import pandas as pd
import pytest

from src.data.fpl import advanced_stat_columns
from src.data.merge import merge_sources
from src.data.validation import find_duplicate_matches, season_team_counts

SEASON = "2026-2027"


def _fd() -> pd.DataFrame:
    """Football-Data style: two completed matches."""
    return pd.DataFrame(
        {
            "season": [SEASON, SEASON],
            "season_start_year": [2026, 2026],
            "match_date": pd.to_datetime(["2026-08-22", "2026-08-22"]),
            "kickoff_utc": pd.to_datetime(["2026-08-22 14:00", "2026-08-22 16:30"], utc=True),
            "home_team": ["Arsenal", "Liverpool"],
            "away_team": ["Chelsea", "Man United"],
            "home_goals": pd.array([2, 1], dtype="Int64"),
            "away_goals": pd.array([0, 1], dtype="Int64"),
            "result": ["H", "D"],
            "home_shots": pd.array([15, 9], dtype="Int64"),
            "result_source": ["football_data", "football_data"],
        }
    )


def _fpl() -> pd.DataFrame:
    """FPL style: the two FD matches (one with a wrong score), one completed
    match FD lacks, and one upcoming fixture."""
    n = 4
    df = pd.DataFrame(
        {
            "season": [SEASON] * n,
            "season_start_year": [2026] * n,
            "gameweek": pd.array([1, 1, 2, 3], dtype="Int64"),
            "kickoff_utc": pd.to_datetime(
                ["2026-08-22 14:00", "2026-08-22 16:30", "2026-08-29 14:00", "2026-09-05 14:00"],
                utc=True,
            ),
            "home_team": ["Arsenal", "Liverpool", "Chelsea", "Man United"],
            "away_team": ["Chelsea", "Man United", "Liverpool", "Arsenal"],
            "finished": pd.array([True, True, True, False], dtype="boolean"),
            "home_goals": pd.array([2, 1, 3, None], dtype="Int64"),
            "away_goals": pd.array([0, 0, 3, None], dtype="Int64"),  # Liverpool game: 1-0 != 1-1
            "fpl_match_id": ["a", "b", "c", "d"],
            "fpl_home_elo": [None] * n,
            "fpl_away_elo": [None] * n,
        }
    )
    for col in advanced_stat_columns():
        df[col] = pd.array([None] * n, dtype="Float64")
    df["home_xg"] = pd.array([2.1, 1.0, 1.5, None], dtype="Float64")
    df["away_xg"] = pd.array([0.4, 0.8, 1.2, None], dtype="Float64")
    return df


@pytest.fixture
def merged():
    return merge_sources(_fd(), _fpl())


def test_target_encoding(merged):
    matches, _, _ = merged
    by_id = matches.set_index("match_id")
    assert by_id.loc["2026-2027_arsenal_chelsea", "target"] == 2  # home win
    assert by_id.loc["2026-2027_liverpool_man-united", "target"] == 1  # draw
    assert by_id.loc["2026-2027_chelsea_liverpool", "target"] == 1


def test_home_away_stats_attached_to_correct_side(merged):
    matches, _, _ = merged
    row = matches.set_index("match_id").loc["2026-2027_arsenal_chelsea"]
    assert (row.home_xg, row.away_xg) == (2.1, 0.4)
    assert row.has_fpl_stats


def test_score_conflict_detected_and_resolved_by_precedence(merged):
    matches, _, conflicts = merged
    row = matches.set_index("match_id").loc["2026-2027_liverpool_man-united"]
    assert (row.home_goals, row.away_goals) == (1, 1)  # Football-Data kept
    assert pd.isna(row.home_xg) and not row.has_fpl_stats  # partial FPL stats dropped
    assert (conflicts["conflict"] == "score_mismatch").sum() == 1


def test_fpl_only_completed_match_is_included(merged):
    matches, _, _ = merged
    row = matches.set_index("match_id").loc["2026-2027_chelsea_liverpool"]
    assert row.result_source == "fpl_core_insights"
    assert row.result == "D"


def test_upcoming_fixture_separate_and_without_outcomes(merged):
    matches, fixtures, _ = merged
    assert fixtures["match_id"].tolist() == ["2026-2027_man-united_arsenal"]
    assert "2026-2027_man-united_arsenal" not in set(matches["match_id"])
    for col in ["home_goals", "away_goals", "result", "target", "home_xg", "home_shots"]:
        assert col not in fixtures.columns


def test_matches_sorted_chronologically(merged):
    matches, _, _ = merged
    assert matches["match_date"].is_monotonic_increasing


def test_duplicate_pairing_detected():
    fd = _fd()
    dup = pd.concat([fd, fd.iloc[[0]]], ignore_index=True)
    assert len(find_duplicate_matches(dup)) == 2


def test_team_playing_twice_on_same_day_detected():
    fd = _fd()
    fd.loc[1, "home_team"] = "Arsenal"  # Arsenal now plays twice on 2026-08-22
    assert len(find_duplicate_matches(fd)) == 2


def test_season_team_counts():
    counts = season_team_counts(_fd())
    assert counts.loc[0, "matches"] == 2
    assert counts.loc[0, "teams"] == 4
