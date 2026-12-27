"""Restoring and predicting must give the same numbers on every platform.

The real models need raw data that can't be committed, so this uses the
synthetic league: features -> register -> delete -> restore -> predict, compared
with probabilities stored in tests/golden/. The real models are checked by the
"Frozen model check" workflow and by ``python -m src.predict.forward_eval --dry-run``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from src.features.build import build_features
from src.models.data import core_feature_list
from src.models.estimators import build_model
from src.predict import engine, production

GOLDEN = Path(__file__).parent / "golden" / "synthetic_poisson.json"
PARAMS = {"poisson_v1": {"alpha": 1.0}, "poisson_v2": {"alpha": 1.0, "dixon_coles": True}}


def model_table(league):
    features = build_features(league)
    goals = league.set_index("match_id")[["home_goals", "away_goals"]].astype(int)
    table = features.join(goals, on="match_id")
    table["target"] = table["target"].astype(int)
    return table.sort_values(["cutoff_utc", "match_id"]).reset_index(drop=True)


@pytest.fixture
def restored(tmp_path, monkeypatch, league):
    """Both models registered on the synthetic league, then rebuilt by restore()."""
    table = model_table(league)
    features = core_feature_list(table)
    models = {}
    for name, params in PARAMS.items():
        model = build_model("poisson", params).fit(table[features], table)
        models[name] = {
            "file": f"{name}.joblib",
            "sha256": "registered-on-another-machine",
            "params": params,
            "fingerprint_season": 2031,
            "fingerprint": production.fingerprint(
                model, table[table["season_start_year"] == 2031], features
            ),
        }
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"training_seasons": [2030, 2031], "models": models}))
    for module in (engine, production):
        monkeypatch.setattr(module, "PROTOCOL_PATH", protocol)
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(production, "PRODUCTION_DIR", tmp_path)
    monkeypatch.setattr(production, "load_model_table", lambda: table)
    assert production.restore() == list(PARAMS)
    return table


def predictions(table) -> dict[str, list]:
    """Unrounded outputs for ten matches from each restored model."""
    rows = table.tail(10)
    out = {}
    for name in PARAMS:
        p = engine.predict_matches(engine.load_production_model(name), rows)
        out[name] = p[[*engine.PCOLS, "exp_goals_home", "exp_goals_away"]].to_numpy().tolist()
    return out


def test_restored_models_match_the_golden_predictions(restored):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = predictions(restored)
    assert actual.keys() == golden.keys()
    for name in golden:
        np.testing.assert_allclose(actual[name], golden[name], rtol=0, atol=1e-7, err_msg=name)


def test_predicting_one_match_or_many_gives_the_same_answer(restored):
    artifact = engine.load_production_model("poisson_v1")
    together = engine.predict_matches(artifact, restored.tail(5))[engine.PCOLS].to_numpy()
    alone = [
        engine.predict_matches(artifact, restored.iloc[[i]])[engine.PCOLS].to_numpy()[0]
        for i in range(len(restored) - 5, len(restored))
    ]
    np.testing.assert_allclose(together, alone, rtol=0, atol=1e-12)
