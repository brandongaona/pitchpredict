"""One test per bug found in the December 2026 audit (docs/audit.md)."""

import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import pytest

from src.dashboard import data as dashboard_data
from src.data import download
from src.features import build
from src.models import evaluate
from src.models.calibration import ece_noise_test
from src.models.estimators import build_model
from src.models.train import gameweek_fold
from src.predict import engine, forward_eval, production, records


# --------------------------------------------------------- stale features -- #
@pytest.fixture
def processed(tmp_path, monkeypatch, league):
    league.to_parquet(tmp_path / "matches.parquet", index=False)
    league.head(2).to_parquet(tmp_path / "fixtures_upcoming.parquet", index=False)
    fingerprint = build.source_fingerprint(
        pd.read_parquet(tmp_path / "matches.parquet"),
        pd.read_parquet(tmp_path / "fixtures_upcoming.parquet"),
    )
    (tmp_path / "feature_schema.json").write_text(json.dumps({"source_fingerprint": fingerprint}))
    monkeypatch.setattr(build, "project_path", lambda key: tmp_path)
    return tmp_path


def test_features_built_from_current_matches_are_accepted(processed):
    build.assert_features_current()


def test_new_results_without_a_feature_rebuild_are_rejected(processed, league):
    league.iloc[:-1].to_parquet(processed / "matches.parquet", index=False)
    with pytest.raises(build.StaleFeaturesError, match="features.build"):
        build.assert_features_current()


def test_a_corrected_score_also_makes_features_stale(processed, league):
    league.loc[3, "home_goals"] += 1
    league.to_parquet(processed / "matches.parquet", index=False)
    with pytest.raises(build.StaleFeaturesError):
        build.assert_features_current()


def test_schema_without_fingerprint_counts_as_stale(processed):
    (processed / "feature_schema.json").write_text("{}")
    with pytest.raises(build.StaleFeaturesError):
        build.assert_features_current()


# ------------------------------------------- forward test without all odds -- #
def _table(n=60, season=2025, seed=0):
    rng = np.random.default_rng(seed)
    hg, ag = rng.poisson(1.5, n), rng.poisson(1.1, n)
    return pd.DataFrame(
        {
            "match_id": [f"{season}_{i}" for i in range(n)],
            "season": f"{season}-{season + 1}",
            "season_start_year": season,
            "x": rng.normal(size=n),
            "home_goals": hg,
            "away_goals": ag,
            "target": np.where(hg > ag, 2, np.where(hg == ag, 1, 0)),
            "cutoff_utc": pd.date_range(f"{season}-08-10", periods=n, tz="UTC"),
            "odds_avg_home": 2.0,
            "odds_avg_draw": 3.5,
            "odds_avg_away": 4.0,
        }
    )


def test_forward_evaluation_survives_matches_without_odds(monkeypatch):
    table = _table(season=2026)
    table.loc[:4, ["odds_avg_home", "odds_avg_draw", "odds_avg_away"]] = np.nan
    model = build_model("poisson", {"alpha": 1.0}).fit(table[["x"]], table)
    monkeypatch.setattr(
        forward_eval,
        "load_production_model",
        lambda name: {"model": model, "name": name, "features": ["x"]},
    )
    protocol = {"forward_test_season": 2026, "models": {"poisson_v1": {}, "poisson_v2": {}}}
    preds, paired = forward_eval.evaluate_forward(protocol, table)
    sizes = preds.groupby("model").size()
    assert sizes["market"] == 55 and sizes["poisson_v1"] == 60  # models keep every match
    assert np.isfinite(paired["market"]["mean_diff"])
    assert paired["poisson_v2"]["mean_diff"] == 0


# --------------------------------------------------------- prediction log -- #
def test_rerunning_the_predictor_does_not_double_count_a_match(tmp_path, monkeypatch):
    (tmp_path / "predictions").mkdir()
    pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m1"],
            "model": ["v1", "v1", "v2"],
            "predicted_at_utc": ["2026-01-02", "2026-01-01", "2026-01-01"],
            "p_away": [0.2, 0.3, 0.1],
            "p_draw": [0.2, 0.3, 0.1],
            "p_home": [0.6, 0.4, 0.8],
        }
    ).to_csv(tmp_path / "predictions" / "prediction_log.csv", index=False)
    monkeypatch.setattr(records, "PREDICTIONS_DIR", tmp_path / "predictions")
    out = dashboard_data.prediction_track_record(pd.DataFrame({"match_id": ["m1"], "target": [2]}))
    assert out.groupby("model").size().to_dict() == {"v1": 1, "v2": 1}
    assert out.set_index("model").loc["v1", "p_home"] == 0.6  # the latest one


# ------------------------------------------------------ executed protocol -- #
def test_reevaluating_never_overwrites_an_executed_protocol(tmp_path):
    path, results = tmp_path / "protocol.json", tmp_path / "results.json"
    assert evaluate.write_protocol({"status": "awaiting"}, path, results) == {"status": "awaiting"}
    path.write_text(json.dumps({"status": "executed"}))
    results.write_text("{}")
    assert evaluate.write_protocol({"status": "awaiting"}, path, results) == {"status": "executed"}
    assert json.loads(path.read_text()) == {"status": "executed"}


# ------------------------------------------------- enhanced CV chronology -- #
def test_postponed_match_played_later_is_not_used_to_fit_an_earlier_block():
    season = pd.DataFrame(
        {
            "gameweek": [14, 15, 20, 21],  # the GW15 match was postponed to February
            "cutoff_utc": pd.to_datetime(
                ["2024-12-04", "2025-02-12", "2025-01-04", "2025-01-14"], utc=True
            ),
        }
    )
    fit, val = gameweek_fold(season, 20, 25)
    assert fit["gameweek"].tolist() == [14] and val["gameweek"].tolist() == [20, 21]


# --------------------------------------------------------- download cache -- #
def test_season_file_cached_mid_season_is_refreshed_after_the_season_ends(tmp_path, monkeypatch):
    path = tmp_path / "EPL_2026_2027.csv"
    path.write_text("x")
    monkeypatch.setattr(download, "_manifest_key", lambda p: "k")
    monkeypatch.setattr(download, "season_start_years", lambda: [2026, 2027])
    complete = download._complete_after(2026)
    assert complete == datetime(2027, 8, 1, tzinfo=UTC)
    mid = {"k": {"downloaded_at": "2026-12-22T00:00:00+00:00"}}
    final = {"k": {"downloaded_at": "2027-08-02T00:00:00+00:00"}}
    assert not download._is_fresh(path, mid, None, complete)
    assert download._is_fresh(path, final, None, complete)
    assert download._complete_after(2027) is None  # the current season uses max_age instead


# ------------------------------------------------------- restoring models -- #
@pytest.fixture
def registered(tmp_path, monkeypatch):
    """A registration whose model file is missing, as on a fresh clone."""
    table = _table()
    model = build_model("poisson", {"alpha": 1.0}).fit(table[["x"]], table)
    protocol = tmp_path / "protocol.json"
    entry = {
        "file": "poisson_v1.joblib",
        "sha256": "registered-elsewhere",
        "params": {"alpha": 1.0},
        "fingerprint_season": 2025,
        "fingerprint": production.fingerprint(model, table, ["x"]),
    }
    protocol.write_text(
        json.dumps({"training_seasons": [2025, 2025], "models": {"poisson_v1": entry}})
    )
    for module in (engine, production):
        monkeypatch.setattr(module, "PROTOCOL_PATH", protocol)
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(production, "PRODUCTION_DIR", tmp_path)
    monkeypatch.setattr(production, "load_model_table", lambda: table)
    monkeypatch.setattr(production, "core_feature_list", lambda t: ["x"])
    return tmp_path, protocol, table


def test_missing_model_is_restored_from_the_registration(registered):
    folder, protocol, table = registered
    before = protocol.read_text()
    with pytest.raises(FileNotFoundError, match="--restore"):
        engine.load_production_model("poisson_v1")
    assert production.restore() == ["poisson_v1"]
    assert engine.load_production_model("poisson_v1")["features"] == ["x"]
    assert production.restore() == []  # present now: nothing to do
    assert protocol.read_text() == before  # the registration never changes


def test_restore_refuses_a_refit_that_predicts_differently(registered, monkeypatch):
    folder, _, table = registered
    monkeypatch.setattr(production, "load_model_table", lambda: table.assign(home_goals=5))
    with pytest.raises(RuntimeError, match="nothing was saved"):
        production.restore()
    assert not (folder / "poisson_v1.joblib").exists()


def test_changing_a_restored_model_is_still_detected(registered):
    folder, _, _ = registered
    production.restore()
    joblib.dump({"model": None}, folder / "poisson_v1.joblib")
    with pytest.raises(engine.ModelIntegrityError):
        engine.load_production_model("poisson_v1")


# ------------------------------------------------------------ calibration -- #
def test_ece_noise_test_separates_noise_from_miscalibration():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([4, 3, 5], size=1500)
    y = (rng.random((1500, 1)) > p.cumsum(axis=1)[:, :2]).sum(axis=1)
    calibrated = ece_noise_test(p, y, n_sim=300)
    assert (calibrated["p_value"] > 0.01).all() and (calibrated["ece"] > 0).all()
    sharpened = p**3 / (p**3).sum(axis=1, keepdims=True)
    assert (ece_noise_test(sharpened, y, n_sim=300)["p_value"] < 0.01).all()
