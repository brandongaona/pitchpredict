import pandas as pd
import pytest

from src.data.teams import (
    UnknownTeamError,
    fpl_code_to_team,
    normalize_team_name,
    normalize_team_series,
    validate_fpl_teams_file,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Man United", "Man United"),
        ("Man Utd", "Man United"),
        ("Manchester United", "Man United"),
        ("Spurs", "Tottenham"),
        ("Nottingham Forest", "Nott'm Forest"),
        ("AFC Bournemouth", "Bournemouth"),
        ("  Brighton  & Hove Albion ", "Brighton"),  # whitespace is normalized
    ],
)
def test_aliases_map_to_canonical(raw, expected):
    assert normalize_team_name(raw) == expected


def test_unknown_team_raises():
    with pytest.raises(UnknownTeamError):
        normalize_team_name("Real Madrid")


def test_series_reports_all_unknown_names():
    with pytest.raises(UnknownTeamError, match="Barcelona.*Real Madrid"):
        normalize_team_series(pd.Series(["Arsenal", "Real Madrid", "Barcelona"]))


def test_fpl_codes_map_and_unknown_code_raises():
    assert fpl_code_to_team(pd.Series([3, 1, 43])).tolist() == ["Arsenal", "Man United", "Man City"]
    with pytest.raises(UnknownTeamError):
        fpl_code_to_team(pd.Series([3, 999]))


def test_fpl_teams_file_mismatch_is_detected():
    good = pd.DataFrame({"code": [3, 6], "name": ["Arsenal", "Spurs"]})
    validate_fpl_teams_file(good)
    bad = pd.DataFrame({"code": [3], "name": ["Chelsea"]})
    with pytest.raises(UnknownTeamError, match="expected Arsenal"):
        validate_fpl_teams_file(bad)
