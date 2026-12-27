"""Leakage tests: features may only use information known before the cutoff.

Strategy: perturb data that a feature must NOT depend on, rebuild, and check
the feature values did not change.
"""

import pandas as pd
import pytest

from src.features.build import build_features, feature_columns

OUTCOME_COLS = [
    "home_goals",
    "away_goals",
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "home_corners",
    "away_corners",
    "home_xg",
    "away_xg",
    "home_possession",
    "away_possession",
]


def _perturb(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Swap every outcome statistic of the selected matches for different values."""
    out = df.copy()
    out.loc[mask, "home_goals"] = out.loc[mask, "away_goals"] + 3
    out.loc[mask, "away_goals"] = 0
    for col in OUTCOME_COLS[2:]:
        out.loc[mask, col] = out.loc[mask, col] * 2 + 7
    out.loc[mask, "target"] = 2
    return out


def _features(df: pd.DataFrame, fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    built = build_features(df, fixtures)
    return built.set_index("match_id")[feature_columns(built)]


def test_modifying_future_matches_does_not_change_earlier_features(league):
    split = pd.Timestamp("2031-08-30")  # mid season 2
    before = _features(league)
    after = _features(_perturb(league, league["match_date"] >= split))
    earlier = league.loc[league["match_date"] < split, "match_id"]
    pd.testing.assert_frame_equal(before.loc[earlier], after.loc[earlier])
    # Sanity: the perturbation did change later features.
    later = league.loc[league["match_date"] > split, "match_id"]
    assert not before.loc[later].equals(after.loc[later])


@pytest.mark.parametrize("position", [0, 5, 31, 45, 59])
def test_target_match_own_stats_do_not_change_its_features(league, position):
    match_id = league["match_id"].iloc[position]
    before = _features(league)
    after = _features(_perturb(league, league["match_id"] == match_id))
    pd.testing.assert_series_equal(before.loc[match_id], after.loc[match_id])


class _Recorder:
    """Test processor: remembers which matches it had absorbed at each snapshot."""

    def __init__(self):
        self.seen: list[str] = []
        self.snapshots: dict[str, list[str]] = {}

    def start_season(self, season, teams):
        pass

    def update(self, match):
        self.seen.append(match.match_id)

    def snapshot(self, target):
        self.snapshots[target["match_id"]] = list(self.seen)
        return {}


def test_engine_only_feeds_matches_finished_before_cutoff(league):
    """Direct invariant on the timeline engine, for every target:
    each absorbed match ended before the cutoff, and with only dates known,
    no match from the same calendar date was absorbed."""
    from src.features.timeline import run_timeline
    from src.features.timing import available_at_utc, cutoff_utc

    recorder = _Recorder()
    run_timeline(league, league, [recorder])
    by_id = league.set_index("match_id")
    available = available_at_utc(league).set_axis(league["match_id"])
    cutoffs = cutoff_utc(league).set_axis(league["match_id"])
    for target_id, seen in recorder.snapshots.items():
        assert target_id not in seen
        assert (available.loc[seen] <= cutoffs[target_id]).all()
        if pd.isna(by_id.loc[target_id, "kickoff_utc"]):
            assert (by_id.loc[seen, "match_date"] < by_id.loc[target_id, "match_date"]).all()
    # And nothing that was available got skipped: the last target saw everything earlier.
    last = league["match_id"].iloc[-1]
    assert len(recorder.snapshots[last]) == int((available <= cutoffs[last]).sum())


def test_same_date_matches_without_kickoff_are_simultaneous(league):
    season1 = league[league["season"] == "2030-2031"]
    date = season1["match_date"].iloc[9]  # a round in the middle of season 1
    same_day = season1[season1["match_date"] == date]
    first, others = same_day["match_id"].iloc[0], same_day["match_id"].iloc[1:]
    before = _features(league)
    after = _features(_perturb(league, league["match_id"] == first))
    pd.testing.assert_frame_equal(before.loc[others], after.loc[others])


def test_same_kickoff_time_matches_cannot_leak(league):
    season2 = league[league["season"] == "2031-2032"]
    rnd = season2[season2["match_date"] == season2["match_date"].iloc[12]]
    simultaneous = rnd[rnd["kickoff_utc"].dt.hour == 14]["match_id"].tolist()
    assert len(simultaneous) == 2
    before = _features(league)
    after = _features(_perturb(league, league["match_id"] == simultaneous[0]))
    pd.testing.assert_series_equal(before.loc[simultaneous[1]], after.loc[simultaneous[1]])


def test_earlier_kickoff_same_day_is_used_once_finished(league):
    """An 11:30 result is known by 14:00 (11:30 + 150 min), so it may be used."""
    season2 = league[league["season"] == "2031-2032"]
    rnd = season2[season2["match_date"] == season2["match_date"].iloc[12]]
    early = rnd[rnd["kickoff_utc"].dt.hour == 11]["match_id"].iloc[0]
    late = rnd[rnd["kickoff_utc"].dt.hour == 14]["match_id"].tolist()
    before = _features(league)
    after = _features(_perturb(league, league["match_id"] == early))
    # Only league-wide features (standings) can see another match's result.
    changed = [m for m in late if not before.loc[m].equals(after.loc[m])]
    assert changed, "a finished earlier match should update the league table"


def test_prediction_cutoff_override_excludes_later_results(league):
    """Predicting before the previous round kicks off must ignore its results."""
    target = league.iloc[-1:].copy()
    history = league.iloc[:-1]
    fixture = target.drop(columns=OUTCOME_COLS + ["target", "result"])
    previous_round = target["match_date"].iloc[0] - pd.Timedelta(days=7)
    # 10:00 UTC on the previous matchday: before its 11:30 and 14:00 kickoffs.
    cutoff = (previous_round + pd.Timedelta(hours=10)).tz_localize("UTC")
    early = fixture.assign(prediction_cutoff_utc=cutoff)
    feat_early = _features(history, early).loc[target["match_id"].iloc[0]]
    # Same as removing the previous round and the target's own round from history.
    truncated = history[history["match_date"] < previous_round]
    feat_trunc = _features(truncated, fixture).loc[target["match_id"].iloc[0]]
    pd.testing.assert_series_equal(feat_early, feat_trunc, check_names=False)


def test_prediction_cutoff_after_kickoff_rejected(league):
    target = league.iloc[-1:].drop(columns=OUTCOME_COLS + ["target", "result"])
    late = target.assign(prediction_cutoff_utc=target["kickoff_utc"] + pd.Timedelta(hours=1))
    with pytest.raises(ValueError, match="must not be after kickoff"):
        build_features(league.iloc[:-1], late)


def test_upcoming_fixture_needs_no_results_and_matches_training_features(league):
    """Training/inference parity: a match predicted as a fixture gets exactly
    the features it gets as a completed training row."""
    last = league.iloc[[-1]]
    as_training = _features(league).loc[last["match_id"].iloc[0]]
    fixture = last.drop(columns=OUTCOME_COLS + ["target", "result", "status"])
    as_fixture = _features(league.iloc[:-1], fixture).loc[last["match_id"].iloc[0]]
    pd.testing.assert_series_equal(as_training, as_fixture)


def test_fixture_target_is_missing(league):
    fixture = league.iloc[[-1]].drop(columns=OUTCOME_COLS + ["target", "result"])
    built = build_features(league.iloc[:-1], fixture)
    row = built[built["status"] == "scheduled"].iloc[0]
    assert pd.isna(row["target"])


def test_duplicate_matches_rejected(league):
    with pytest.raises(ValueError, match="Duplicate"):
        build_features(pd.concat([league, league.iloc[[3]]], ignore_index=True))


def test_incomplete_history_rejected(league):
    bad = league.copy()
    bad.loc[4, "home_goals"] = pd.NA
    with pytest.raises(ValueError, match="completed"):
        build_features(bad)


def test_results_shuffled_input_order_gives_same_features(league):
    shuffled = league.sample(frac=1, random_state=42)
    pd.testing.assert_frame_equal(
        _features(league), _features(shuffled).loc[_features(league).index]
    )
