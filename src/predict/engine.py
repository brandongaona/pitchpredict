"""Phase 5: prediction engine.

Loads a frozen production model, checks it against the forward-test
registration (file hash), and turns point-in-time features into match
probabilities, expected goals and the most likely scorelines.

The same function serves upcoming fixtures and the forward-test evaluation,
so live predictions and evaluated predictions cannot drift apart.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.predict.production import PROTOCOL_PATH, restored_hashes, sha256

PCOLS = ["p_away", "p_draw", "p_home"]


class ModelIntegrityError(RuntimeError):
    """A frozen model file does not match its registered hash."""


def load_production_model(name: str) -> dict[str, Any]:
    """Load ``models/production/<name>.joblib`` and verify its sha256.

    The file must be the registered one, or a refit that ``production
    --restore`` has proved gives the registered predictions.
    """
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(
            "No forward-test registration: run python -m src.predict.production"
        )
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if name not in protocol["models"]:
        raise KeyError(f"{name!r} is not a registered model: {sorted(protocol['models'])}")
    entry = protocol["models"][name]
    path = PROJECT_ROOT / entry["file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is missing: trained models are not in git. "
            "Run python -m src.predict.production --restore"
        )
    if sha256(path) not in {entry["sha256"], restored_hashes().get(name)}:
        raise ModelIntegrityError(f"{path} differs from the registered model")
    return joblib.load(path)


def _scoreline_text(grid: np.ndarray, k: int) -> list[str]:
    """The k most likely scorelines per match, e.g. '1-1 12%; 1-0 11%'."""
    n, g, _ = grid.shape
    flat = grid.reshape(n, -1)
    top = np.argsort(-flat, axis=1)[:, :k]
    return ["; ".join(f"{i // g}-{i % g} {flat[r, i]:.0%}" for i in top[r]) for r in range(n)]


def predict_matches(
    artifact: dict[str, Any], features: pd.DataFrame, top_scorelines: int = 3
) -> pd.DataFrame:
    """Probabilities, expected goals and likely scorelines for each row."""
    model = artifact["model"]
    X = features[artifact["features"]]
    proba = model.predict_proba(X)
    lam, mu = model.expected_goals(X)
    grid = model.score_matrix(X)
    meta = [
        c
        for c in [
            "match_id",
            "season",
            "season_start_year",
            "match_date",
            "kickoff_utc",
            "home_team",
            "away_team",
            "target",
        ]
        if c in features
    ]
    out = features[meta].reset_index(drop=True).copy()
    out[PCOLS] = proba
    out["exp_goals_home"] = lam
    out["exp_goals_away"] = mu
    out["top_scorelines"] = _scoreline_text(grid, top_scorelines)
    out["model"] = artifact["name"]
    return out
