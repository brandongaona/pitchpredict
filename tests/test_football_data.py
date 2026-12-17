import pandas as pd
import pytest

from src.data.football_data import (
    parse_dates,
    standardize_season,
    uk_local_to_utc,
    validate_results,
)


def _raw(**overrides) -> pd.DataFrame:
    base = {
        "Div": ["E0", "E0"],
        "Date": ["14/08/10", "15/08/10"],
        "HomeTeam": ["Aston Villa", "Man United"],
        "AwayTeam": ["West Ham", "Newcastle"],
        "FTHG": [3, 1],
        "FTAG": [0, 1],
        "FTR": ["H", "D"],
        "HS": [23, 10],
        "AS": [12, 8],
        "BbAvH": [1.96, 1.3],
        "BbAvD": [3.3, 5.0],
        "BbAvA": [4.03, 9.0],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_parse_dates_handles_both_year_formats_day_first():
    parsed = parse_dates(pd.Series(["03/04/21", "03/04/2021"]))
    assert parsed.tolist() == [pd.Timestamp("2021-04-03")] * 2


def test_parse_dates_rejects_garbage():
    with pytest.raises(ValueError, match="Unparseable"):
        parse_dates(pd.Series(["2021-04-03x"]))


def test_uk_time_converted_to_utc_across_daylight_saving():
    dates = pd.Series(pd.to_datetime(["2024-08-17", "2024-12-26"]))
    utc = uk_local_to_utc(dates, pd.Series(["15:00", "15:00"]))
    # August is BST (UTC+1), December is GMT (UTC+0).
    assert utc.dt.hour.tolist() == [14, 15]
    assert str(utc.dt.tz) == "UTC"


def test_standardize_assigns_home_and_away_correctly():
    out = standardize_season(_raw(), 2010)
    row = out.iloc[0]
    assert (row.home_team, row.away_team) == ("Aston Villa", "West Ham")
    assert (row.home_goals, row.away_goals) == (3, 0)
    assert (row.home_shots, row.away_shots) == (23, 12)
    assert out["season"].iloc[0] == "2010-2011"


def test_missing_columns_become_na_not_zero():
    out = standardize_season(_raw(), 2010)
    # No HC/AC (corners) or Time in this raw data.
    assert out["home_corners"].isna().all()
    assert out["kickoff_utc"].isna().all()


def test_market_average_odds_source_is_recorded():
    out = standardize_season(_raw(), 2010)
    assert out["odds_avg_source"].iloc[0] == "BbAv"
    assert out["odds_avg_home"].iloc[0] == pytest.approx(1.96)


def test_non_premier_league_division_rejected():
    with pytest.raises(ValueError, match="divisions"):
        standardize_season(_raw(Div=["E0", "E1"]), 2010)


def test_result_inconsistent_with_goals_rejected():
    out = standardize_season(_raw(FTR=["A", "D"]), 2010)
    with pytest.raises(ValueError, match="Result does not match"):
        validate_results(out)
