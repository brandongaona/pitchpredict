import pandas as pd

from src.data.fpl import standardize_season


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gameweek": [1, 1, 2],
            "kickoff_time": [
                "2025-08-16T14:00:00+00:00",
                "2025-08-16 16:30:00",
                "2025-08-23T14:00:00",
            ],
            "home_team": [3, 14, 43],
            "away_team": [8, 1, 3],
            "home_score": [2, 1, None],
            "away_score": [1, 1, None],
            "finished": [True, True, False],
            "home_possession": [55, 0, 50],
            "away_possession": [45, 0, 50],
            "home_expected_goals_xg": [1.8, 0, 1.0],
            "away_expected_goals_xg": [0.9, 0, 1.0],
        }
    )


def test_codes_map_to_teams_and_sides_kept():
    out = standardize_season(_raw(), "2025-2026")
    assert out.loc[0, ["home_team", "away_team"]].tolist() == ["Arsenal", "Chelsea"]
    assert out.loc[0, "home_xg"] == 1.8
    assert out.loc[0, "away_xg"] == 0.9


def test_naive_and_offset_kickoffs_are_both_utc():
    out = standardize_season(_raw(), "2025-2026")
    assert str(out["kickoff_utc"].dt.tz) == "UTC"
    assert out.loc[0, "kickoff_utc"] == pd.Timestamp("2025-08-16 14:00", tz="UTC")
    assert out.loc[1, "kickoff_utc"] == pd.Timestamp("2025-08-16 16:30", tz="UTC")


def test_unfinished_fixture_has_no_outcome_or_stats():
    """Upcoming fixtures must not carry results or match statistics."""
    out = standardize_season(_raw(), "2025-2026")
    fixture = out.loc[2]
    assert not fixture["finished"]
    assert pd.isna(fixture["home_goals"]) and pd.isna(fixture["away_goals"])
    assert pd.isna(fixture["home_xg"]) and pd.isna(fixture["home_possession"])


def test_all_zero_stats_treated_as_missing():
    out = standardize_season(_raw(), "2025-2026")
    assert pd.isna(out.loc[1, "home_possession"])
    assert pd.isna(out.loc[1, "home_xg"])


def test_absent_columns_are_na():
    out = standardize_season(_raw(), "2025-2026")
    assert out["home_clearances"].isna().all()
