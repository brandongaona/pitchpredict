"""Forecast records: complete, pre-match, immutable, and separate from the test."""

import inspect

import numpy as np
import pandas as pd
import pytest

from src.dashboard import data as dashboard_data
from src.data import download
from src.predict import forward_eval, records

NOW = pd.Timestamp("2026-12-28 09:00", tz="UTC")


def record(match="m1", model="poisson_v1", made=NOW, kickoff="2026-12-30T15:00:00+00:00", **extra):
    row = dict.fromkeys(records.COLUMNS, "x")
    row |= {
        "match_id": match, "model": model, "kickoff_utc": kickoff,
        "predicted_at_utc": made.isoformat(),
        "information_cutoff_utc": (made - pd.Timedelta(hours=1)).isoformat(),
        "p_away": 0.2, "p_draw": 0.3, "p_home": 0.5,
        "exp_goals_home": 1.5, "exp_goals_away": 1.0,
    }  # fmt: skip
    return pd.DataFrame([row | extra])[records.COLUMNS]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "PREDICTIONS_DIR", tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"made": pd.Timestamp("2026-12-30 15:00", tz="UTC")}, "after kickoff"),
        ({"information_cutoff_utc": "2026-12-29T00:00:00+00:00"}, "information cutoff"),
        ({"p_home": 0.9}, "sum to 1"),
        ({"model_sha256": None}, "missing"),
        ({"kickoff_utc": None}, "missing"),
    ],
)
def test_invalid_forecasts_are_refused(folder, bad, message):
    with pytest.raises(ValueError, match=message):
        records.save_records(record(**bad), NOW)
    assert records.record_files() == []


def test_an_existing_record_file_can_never_be_overwritten(folder):
    records.save_records(record(), NOW)
    before = records.record_files()[0].read_bytes()
    with pytest.raises(FileExistsError):
        records.save_records(record("m2"), NOW)  # same second, different forecast
    assert records.record_files()[0].read_bytes() == before


def test_only_the_latest_forecast_decides_what_is_new(folder):
    later = [NOW + pd.Timedelta(hours=h) for h in range(3)]
    assert len(records.save_records(record(input_hash="a"), later[0])) == 1
    assert len(records.save_records(record(input_hash="b"), later[1])) == 1
    # Data corrected back to "a": this differs from the latest, so it is recorded.
    assert len(records.save_records(record(input_hash="a"), later[2])) == 1


def test_original_log_is_read_but_never_written(folder):
    log = folder / "prediction_log.csv"
    pd.DataFrame({"match_id": ["old"], "model": ["poisson_v1"]}).to_csv(log, index=False)
    before = log.read_bytes()
    records.save_records(record(), NOW)
    assert log.read_bytes() == before
    assert records.load_records()["match_id"].tolist() == ["old", "m1"]


def test_track_record_uses_the_last_forecast_before_the_actual_kickoff(folder):
    """Brought forward: the forecast made after the real kickoff must not count."""
    for hours, p_home in [(0, 0.5), (1, 0.6), (30, 0.4)]:
        made = NOW + pd.Timedelta(hours=hours)
        records.save_records(record(made=made, p_home=p_home, p_away=0.7 - p_home,
                                    input_hash=str(hours)), made)  # fmt: skip
    played = pd.DataFrame(
        {
            "match_id": ["m1"],
            "target": [2],
            "kickoff_utc": pd.to_datetime(["2026-12-29 12:00"], utc=True),
        }
    )
    out = dashboard_data.prediction_track_record(played)
    assert len(out) == 1 and out.loc[0, "p_home"] == 0.6
    assert out.loc[0, "log_loss"] == pytest.approx(-np.log(0.6))


def test_forward_test_never_reads_the_prediction_records():
    """The registered rule scores every completed match with the frozen models."""
    source = inspect.getsource(forward_eval)
    assert "src.predict.records" not in source and "prediction_log" not in source


def test_feature_config_version_changes_with_settings_or_features(monkeypatch):
    base = records.feature_config_version(["a", "b"])
    assert base == records.feature_config_version(["a", "b"])
    assert base != records.feature_config_version(["b", "a"])
    monkeypatch.setitem(records.load_config()["features"], "h2h_meetings", 99)
    assert base != records.feature_config_version(["a", "b"])


@pytest.mark.parametrize("content", [b"", b"  \n", b"<!DOCTYPE html><html>Down</html>"])
def test_an_error_page_never_replaces_a_good_raw_file(tmp_path, monkeypatch, content):
    class Response:
        status_code, ok = 200, True

    Response.content = content
    monkeypatch.setattr(download.requests, "get", lambda *a, **k: Response())
    monkeypatch.setattr(download, "PROJECT_ROOT", tmp_path)
    path = tmp_path / "file.csv"
    path.write_text("good")
    result = download.fetch_to_file("https://example.test", path, {}, force=True)
    assert result.status == "failed" and path.read_text() == "good"
