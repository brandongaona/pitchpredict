"""Correctness of individual feature calculations on hand-checkable data."""

import math

import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features, feature_columns
from src.features.elo import expected_home_score, goal_diff_multiplier
from src.features.feature_sets import CORE_GROUPS, feature_groups, select_features


def _match(mid, date, home, away, hg, ag, season="2030-2031", kickoff=None, **stats):
    return {
        "match_id": mid,
        "season": season,
        "season_start_year": int(season[:4]),
        "match_date": pd.Timestamp(date),
        "kickoff_utc": pd.Timestamp(kickoff, tz="UTC") if kickoff else pd.NaT,
        "home_team": home,
        "away_team": away,
        "home_goals": hg,
        "away_goals": ag,
        "target": 2 if hg > ag else 1 if hg == ag else 0,
        **stats,
    }


def _frame(rows):
    df = pd.DataFrame(rows)
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    df[["home_goals", "away_goals"]] = df[["home_goals", "away_goals"]].astype("Int64")
    df["target"] = df["target"].astype("Int64")
    return df


def _by_id(df):
    return build_features(df).set_index("match_id")


# ---------------------------------------------------------------- Elo ----- #
def test_elo_snapshot_is_pre_match_and_update_is_correct():
    df = _frame(
        [
            _match("m1", "2030-08-10", "A", "B", 2, 0),
            _match("m2", "2030-08-17", "A", "C", 1, 1),
            _match("m3", "2030-08-17", "B", "D", 0, 0),
        ]
    )
    f = _by_id(df)
    # First match: both clubs at the initial rating, before the result.
    assert f.loc["m1", "home_elo"] == 1500 and f.loc["m1", "away_elo"] == 1500
    # A beat B 2-0: delta = K * G(2) * (1 - E), with E using 50 pts home advantage.
    e = expected_home_score(1500, 1500, 50)
    delta = 20 * goal_diff_multiplier(2) * (1 - e)
    assert f.loc["m2", "home_elo"] == pytest.approx(1500 + delta)
    assert f.loc["m3", "home_elo"] == pytest.approx(1500 - delta)
    assert f.loc["m2", "away_elo"] == 1500  # C has not played yet


def test_goal_diff_multiplier_values():
    assert [goal_diff_multiplier(m) for m in (0, 1, 2, 3, 5)] == [1, 1, 1.5, 14 / 8, 16 / 8]


def test_promoted_team_inherits_relegated_rating(league):
    f = build_features(league).set_index("match_id")
    s1 = league[league["season"] == "2030-2031"]
    # F's rating after its last season-1 match = G's rating in its first match.
    last_f = s1[(s1["home_team"] == "F") | (s1["away_team"] == "F")].iloc[-1]
    # Rebuild F's post-match rating from the pre-match one and the update.
    pre = f.loc[last_f["match_id"]]
    is_home = last_f["home_team"] == "F"
    r_f, r_o = (pre["home_elo"], pre["away_elo"]) if is_home else (pre["away_elo"], pre["home_elo"])
    hg, ag = int(last_f["home_goals"]), int(last_f["away_goals"])
    e = expected_home_score(pre["home_elo"], pre["away_elo"], 50)
    s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
    delta = 20 * goal_diff_multiplier(hg - ag) * (s - e)
    final_f = r_f + delta if is_home else r_f - delta
    s2 = league[league["season"] == "2031-2032"]
    first_g = s2[(s2["home_team"] == "G") | (s2["away_team"] == "G")].iloc[0]
    side = "home" if first_g["home_team"] == "G" else "away"
    assert f.loc[first_g["match_id"], f"{side}_elo"] == pytest.approx(final_f)
    assert f.loc[first_g["match_id"], f"{side}_is_promoted"] == 1.0


def test_elo_ratings_sum_is_conserved(league):
    f = build_features(league)
    first_round = f[f["match_date"] == f["match_date"].min()]
    assert (first_round["home_elo"] + first_round["away_elo"]).sum() == pytest.approx(6 * 1500)


# ------------------------------------------------------- home / away ------ #
def test_home_and_away_stats_assigned_to_correct_team():
    """A scores 5 at home (m1) and 0 away (m2)."""
    df = _frame(
        [
            _match("m1", "2030-08-10", "A", "B", 5, 0, home_shots=20, away_shots=3),
            _match("m2", "2030-08-17", "C", "A", 2, 0, home_shots=10, away_shots=4),
            _match("m3", "2030-08-24", "A", "C", 1, 1, home_shots=8, away_shots=9),
            _match("m4", "2030-08-31", "B", "A", 0, 0, home_shots=6, away_shots=7),
        ]
    )
    f = _by_id(df)
    # m3: A at home, C away.
    assert f.loc["m3", "home_gf_avg_last3"] == pytest.approx(2.5)  # A: 5 and 0
    assert f.loc["m3", "home_shots_for_avg"] == pytest.approx(12)  # A: 20 and 4
    assert f.loc["m3", "home_venue_gf_avg"] == 5  # A's home games only
    assert f.loc["m3", "away_gf_avg_last3"] == 2  # C scored 2 in m2
    assert math.isnan(f.loc["m3", "away_venue_gf_avg"])  # C never played away
    assert f.loc["m3", "away_venue_n"] == 0
    # m4: B at home, A away.
    assert f.loc["m4", "away_gf_avg_last3"] == pytest.approx(2.0)  # A: 5, 0, 1
    assert f.loc["m4", "away_venue_gf_avg"] == 0  # A's away games: m2 only
    assert math.isnan(f.loc["m4", "home_venue_gf_avg"])  # B never played at home
    assert f.loc["m4", "home_ga_avg_last3"] == 5  # B conceded 5 in m1


def test_shot_ratios_are_ratio_of_sums():
    df = _frame(
        [
            _match(
                "m1",
                "2030-08-10",
                "A",
                "B",
                1,
                0,
                home_shots=2,
                away_shots=5,
                home_shots_on_target=1,
                away_shots_on_target=1,
            ),
            _match(
                "m2",
                "2030-08-17",
                "A",
                "C",
                1,
                0,
                home_shots=18,
                away_shots=5,
                home_shots_on_target=9,
                away_shots_on_target=1,
            ),
            _match(
                "m3",
                "2030-08-24",
                "A",
                "D",
                0,
                0,
                home_shots=1,
                away_shots=1,
                home_shots_on_target=1,
                away_shots_on_target=1,
            ),
        ]
    )
    f = _by_id(df)
    assert f.loc["m3", "home_shot_conversion"] == pytest.approx(2 / 20)  # not mean(1/2, 1/18)
    assert f.loc["m3", "home_shot_accuracy"] == pytest.approx(10 / 20)


# ------------------------------------------------------ missing history --- #
def test_missing_history_is_nan_with_zero_counts():
    df = _frame([_match("m1", "2030-08-10", "A", "B", 1, 0)])
    row = _by_id(df).loc["m1"]
    for col in [
        "home_ppg_last5",
        "home_gf_avg_last10",
        "home_venue_ppg",
        "home_shots_for_avg",
        "home_xg_for_avg",
        "home_days_since_last_match",
        "h2h_home_ppg",
        "home_league_position",
        "home_unbeaten_streak",
    ]:
        assert math.isnan(row[col]), col
    for col in ["home_n_last5", "home_venue_n", "home_adv_n", "h2h_n", "home_season_played"]:
        assert row[col] == 0, col
    assert row["home_elo"] == 1500


def test_missing_stats_are_not_treated_as_zero():
    """Matches without shot data must not drag shot averages towards 0."""
    df = _frame(
        [
            _match("m1", "2030-08-10", "A", "B", 1, 0, home_shots=10, away_shots=4),
            _match("m2", "2030-08-17", "A", "C", 1, 0, home_shots=np.nan, away_shots=np.nan),
            _match("m3", "2030-08-24", "A", "D", 0, 0, home_shots=1, away_shots=1),
        ]
    )
    assert _by_id(df).loc["m3", "home_shots_for_avg"] == 10


# ---------------------------------------------------- standings / h2h ----- #
def test_standings_before_match():
    df = _frame(
        [
            _match("m1", "2030-08-10", "A", "B", 3, 0),
            _match("m2", "2030-08-10", "C", "D", 1, 1),
            _match("m3", "2030-08-17", "B", "C", 0, 0),
            _match("m4", "2030-08-17", "D", "A", 0, 2),
        ]
    )
    f = _by_id(df)
    # After round 1: A 3 pts (+3), C/D 1 pt (C ahead by name), B 0.
    assert f.loc["m3", "home_league_position"] == 4  # B
    assert f.loc["m4", "away_league_position"] == 1  # A
    assert f.loc["m4", "away_season_ppg"] == 3


def test_head_to_head_from_current_home_perspective():
    df = _frame(
        [
            _match("m1", "2030-08-10", "A", "B", 3, 0),
            _match("m2", "2030-08-17", "B", "A", 2, 1),
            _match("m3", "2030-08-24", "B", "A", 0, 0, season="2030-2031"),
        ]
    )
    # Third meeting is not allowed in one season by the duplicate check, so
    # put it in the next season.
    df.loc[2, ["season", "season_start_year"]] = ["2031-2032", 2031]
    f = _by_id(df)
    row = f.loc["m3"]  # B at home vs A; previous: A won 3-0, B won 2-1
    assert row["h2h_n"] == 2
    assert row["h2h_home_win_rate"] == 0.5
    assert row["h2h_home_gd_avg"] == pytest.approx(((-3) + 1) / 2)


# --------------------------------------------------------- feature sets --- #
def test_every_feature_has_one_group_and_no_forbidden_columns(league):
    built = build_features(league)
    cols = feature_columns(built)
    groups = feature_groups(cols)
    assert sum(len(v) for v in groups.values()) == len(cols)
    assert not [c for c in cols if c.startswith(("odds", "fpl_"))]
    core = select_features(cols, CORE_GROUPS)
    assert not [c for c in core if "xg" in c or "possession" in c]


def test_rest_days_are_capped():
    """A club returning after years away must not produce a huge outlier."""
    df = _frame(
        [
            _match("m1", "2030-08-10", "A", "B", 1, 0),
            _match("m2", "2034-08-12", "A", "C", 1, 0, season="2034-2035"),
        ]
    )
    assert _by_id(df).loc["m2", "home_days_since_last_match"] == 21


def test_no_crowd_flag():
    df = _frame([_match("m1", "2020-10-03", "A", "B", 1, 0, season="2020-2021")])
    assert _by_id(df).loc["m1", "no_crowd"] == 1.0
