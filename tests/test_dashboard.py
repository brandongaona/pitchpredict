import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.dashboard import data
from src.models.estimators import build_model
from src.predict import records


def _artifact(n=300, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "home_goals": rng.poisson(1.5, n),
            "away_goals": rng.poisson(1.1, n),
            "cutoff_utc": pd.date_range("2020-01-01", periods=n, tz="UTC"),
        }
    )
    model = build_model("poisson", {"alpha": 1.0}).fit(frame[["x"]], frame)
    return {"model": model, "features": ["x"], "name": "poisson_v1"}, frame


def test_scoreline_grid_folds_the_tail_and_sums_to_one():
    art, frame = _artifact()
    grid = data.scoreline_grid(art, frame.head(1))
    assert grid.shape == (7, 7) and grid.index[-1] == "6+"
    assert grid.to_numpy().sum() == pytest.approx(1.0)
    full = art["model"].score_matrix(frame.head(1)[["x"]])[0]
    assert grid.loc["1", "1"] == pytest.approx(full[1, 1])


def test_current_elo_uses_each_teams_next_fixture():
    fx = pd.DataFrame(
        {
            "cutoff_utc": pd.to_datetime(["2026-12-20", "2026-12-19", "2026-12-26"], utc=True),
            "home_team": ["A", "C", "B"],
            "away_team": ["B", "D", "A"],
            "home_elo": [1600.0, 1500.0, 9999.0],
            "away_elo": [1550.0, 1450.0, 9999.0],
        }
    )
    elo = data.current_elo(fx).set_index("team")["elo"]
    assert elo.to_dict() == {"A": 1600.0, "B": 1550.0, "C": 1500.0, "D": 1450.0}


def test_elo_history_has_one_row_per_team_per_match():
    m = pd.DataFrame(
        {
            "match_date": ["2026-08-01", "2026-08-08"],
            "season": "2026-2027",
            "home_team": ["A", "B"],
            "away_team": ["B", "A"],
            "home_elo": [1500.0, 1490.0],
            "away_elo": [1500.0, 1510.0],
        }
    )
    h = data.elo_history(m)
    assert len(h) == 4
    assert h[h["team"] == "A"]["elo"].tolist() == [1500.0, 1510.0]


def test_track_record_scores_only_played_matches(tmp_path, monkeypatch):
    (tmp_path / "predictions").mkdir()
    pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "model": "poisson_v1",
            "predicted_at_utc": "2026-12-18T01:00:37+00:00",
            "p_away": [0.2, 0.3],
            "p_draw": [0.3, 0.3],
            "p_home": [0.5, 0.4],
        }
    ).to_csv(tmp_path / "predictions" / "prediction_log.csv", index=False)
    monkeypatch.setattr(records, "PREDICTIONS_DIR", tmp_path / "predictions")
    matches = pd.DataFrame({"match_id": ["m1"], "target": [2]})
    out = data.prediction_track_record(matches)
    assert out.loc[0, "log_loss"] == pytest.approx(-np.log(0.5))
    assert out.loc[0, "result"] == "Home win"
    assert np.isnan(out.loc[1, "log_loss"])


@pytest.mark.skipif(
    not (data.PROCESSED / "feature_schema.json").exists()
    or not (PROJECT_ROOT / "models" / "production" / "poisson_v1.joblib").exists(),
    reason="needs built features and production models",
)
def test_app_runs_end_to_end_without_exceptions():
    app = AppTest.from_file(
        str(PROJECT_ROOT / "src" / "dashboard" / "app.py"), default_timeout=60
    ).run()
    assert not app.exception
    assert app.title[0].value == "PitchPredict"
