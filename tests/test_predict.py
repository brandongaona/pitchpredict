import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.estimators import build_model
from src.predict import engine, forward_eval, production
from src.predict.predict import next_match_per_team


def _fixtures(rows):
    return pd.DataFrame(
        [
            {
                "match_id": f"m{i}",
                "home_team": h,
                "away_team": a,
                "cutoff_utc": pd.Timestamp(t, tz="UTC"),
            }
            for i, (h, a, t) in enumerate(rows)
        ]
    )


def test_only_each_teams_next_fixture_is_predicted():
    fx = _fixtures(
        [
            ("A", "B", "2026-12-19"),
            ("C", "D", "2026-12-19"),
            ("A", "C", "2026-12-26"),
            ("E", "F", "2026-12-26"),
        ]
    )
    out = next_match_per_team(fx, pd.Timestamp("2026-12-18", tz="UTC"), days=10)
    assert out["match_id"].tolist() == ["m0", "m1", "m3"]


def test_stale_fixture_blocks_its_teams_and_is_skipped():
    fx = _fixtures([("A", "B", "2026-12-15"), ("A", "C", "2026-12-20"), ("D", "E", "2026-12-20")])
    out = next_match_per_team(fx, pd.Timestamp("2026-12-18", tz="UTC"), days=10)
    assert out["match_id"].tolist() == ["m2"]


def test_day_window_is_respected():
    fx = _fixtures([("A", "B", "2026-12-19"), ("C", "D", "2027-01-20")])
    out = next_match_per_team(fx, pd.Timestamp("2026-12-18", tz="UTC"), days=10)
    assert out["match_id"].tolist() == ["m0"]


def _synthetic_table(n=400, season=2026, seed=0):
    rng = np.random.default_rng(seed)
    hg, ag = rng.poisson(1.5, n), rng.poisson(1.1, n)
    target = np.where(hg > ag, 2, np.where(hg == ag, 1, 0))
    return pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(n)],
            "season": f"{season}-{season + 1}",
            "season_start_year": season,
            "x": rng.normal(size=n),
            "home_goals": hg,
            "away_goals": ag,
            "target": target,
            "cutoff_utc": pd.date_range("2026-08-01", periods=n, freq="D", tz="UTC"),
            "odds_avg_home": 2.0,
            "odds_avg_draw": 3.5,
            "odds_avg_away": 4.0,
        }
    )


def _artifact(table, name, **params):
    model = build_model("poisson", {"alpha": 1.0, **params}).fit(table[["x"]], table)
    return {"model": model, "name": name, "features": ["x"], "params": params}


def test_predict_matches_outputs_valid_probabilities_and_scorelines():
    table = _synthetic_table()
    out = engine.predict_matches(_artifact(table, "poisson_v1", dixon_coles=True), table)
    np.testing.assert_allclose(out[engine.PCOLS].sum(axis=1), 1.0)
    assert (out["exp_goals_home"] > 0).all()
    assert out["top_scorelines"].str.match(r"^\d+-\d+ \d+%; \d+-\d+ \d+%; \d+-\d+ \d+%$").all()


def test_tampered_model_file_is_rejected(tmp_path, monkeypatch):
    table = _synthetic_table(n=50)
    path = tmp_path / "poisson_v1.joblib"
    joblib.dump(_artifact(table, "poisson_v1"), path)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "models": {
                    "poisson_v1": {"file": "poisson_v1.joblib", "sha256": production.sha256(path)}
                }
            }
        )
    )
    monkeypatch.setattr(engine, "PROTOCOL_PATH", protocol)
    monkeypatch.setattr(engine, "PROJECT_ROOT", tmp_path)
    assert engine.load_production_model("poisson_v1")["name"] == "poisson_v1"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(engine.ModelIntegrityError):
        engine.load_production_model("poisson_v1")


def test_forward_evaluation_pairs_every_model_with_v1(monkeypatch):
    table = _synthetic_table()
    arts = {
        "poisson_v1": _artifact(table, "poisson_v1"),
        "poisson_v2": _artifact(table, "poisson_v2", dixon_coles=True),
    }
    monkeypatch.setattr(forward_eval, "load_production_model", lambda name: arts[name])
    protocol = {"forward_test_season": 2026, "models": {k: {} for k in arts}}
    preds, paired = forward_eval.evaluate_forward(protocol, table)
    assert set(paired) == {"poisson_v2", "market"}
    assert preds.groupby("model").size().eq(len(table)).all()
    assert (
        paired["poisson_v2"]["ci_low"]
        <= paired["poisson_v2"]["mean_diff"]
        <= paired["poisson_v2"]["ci_high"]
    )


def test_halflife_on_grid_edge_is_refused():
    cv = pd.DataFrame(
        {
            "halflife_days": [365.0, 730.0, np.nan],
            "dixon_coles": [True] * 3,
            "cv_log_loss": [0.90, 0.95, 0.96],
        }
    )
    with pytest.raises(RuntimeError, match="edge"):
        production.choose_halflife(cv)


def _cfg():
    return {
        "production": {"forward_test_season": 2026},
        "models": {"core_split": {"test": [2024, 2025]}},
    }


def test_tuning_never_reaches_the_forward_test_season():
    with pytest.raises(ValueError, match="forward-test"):
        production.check_tuning_seasons(2026, _cfg())


def test_test_seasons_need_the_one_time_evaluation_first(tmp_path, monkeypatch):
    monkeypatch.setattr(production, "project_path", lambda key: tmp_path)
    with pytest.raises(ValueError, match="one-time"):
        production.check_tuning_seasons(2025, _cfg())
    production.check_tuning_seasons(2023, _cfg())  # pre-test seasons are fine
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "test_results.json").write_text("{}")
    production.check_tuning_seasons(2025, _cfg())  # allowed once the test has run
