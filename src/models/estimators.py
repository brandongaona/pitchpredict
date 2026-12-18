"""Model definitions.

Every model exposes ``fit(X, frame)`` and ``predict_proba(X)``, where
``frame`` is the training slice of the model table (Poisson needs goals) and
probabilities are always returned in the canonical order
[away_win, draw, home_win], read from the fitted model's ``classes_`` rather
than assumed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import load_config
from src.models.data import CLASSES


def proba_in_class_order(model: Any, X: pd.DataFrame) -> np.ndarray:
    """``predict_proba`` reordered to CLASSES using ``model.classes_``.

    Classes missing from the training data get probability 0 (then the row
    is renormalised), so the output always has exactly 3 columns.
    """
    raw = model.predict_proba(X)
    out = np.zeros((len(X), len(CLASSES)))
    for column, cls in enumerate(model.classes_):
        out[:, CLASSES.index(int(cls))] = raw[:, column]
    return out / out.sum(axis=1, keepdims=True)


def _preprocessor() -> list:
    """Median imputation (+ missing indicators) then standardisation.

    Imputation statistics are learned on the training fold only, inside the
    pipeline, so validation data never influences them.
    """
    return [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]


class SklearnClassifier:
    """Wrap an sklearn classifier in the common fit/predict_proba interface."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, frame: pd.DataFrame) -> "SklearnClassifier":
        self.estimator.fit(X, frame["target"].to_numpy())
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return proba_in_class_order(self.estimator, X)


class PoissonOutcomeModel:
    """Two Poisson regressions (home goals, away goals) -> outcome probabilities.

    Goals are modelled as independent Poisson variables with means
    lambda_home(x) and lambda_away(x) (log link). Then
        P(home win) = sum_{i > j} P(H = i) P(A = j)
        P(draw)     = sum_i       P(H = i) P(A = i)
        P(away win) = sum_{i < j} P(H = i) P(A = j)
    truncated at ``max_goals`` and renormalised. Independence ignores the
    slight excess of real draws (Dixon-Coles correct for this).
    """

    def __init__(self, alpha: float, max_goals: int) -> None:
        self.alpha = alpha
        self.max_goals = max_goals
        self.home = make_pipeline(*_preprocessor(), PoissonRegressor(alpha=alpha, max_iter=1000))
        self.away = make_pipeline(*_preprocessor(), PoissonRegressor(alpha=alpha, max_iter=1000))

    def fit(self, X: pd.DataFrame, frame: pd.DataFrame) -> "PoissonOutcomeModel":
        self.home.fit(X, frame["home_goals"].astype(float).to_numpy())
        self.away.fit(X, frame["away_goals"].astype(float).to_numpy())
        return self

    # Log-link models can extrapolate to absurd rates on unusual inputs; no
    # Premier League side averages outside this range.
    MIN_RATE, MAX_RATE = 0.05, 6.0

    def expected_goals(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        clip = (self.MIN_RATE, self.MAX_RATE)
        return np.clip(self.home.predict(X), *clip), np.clip(self.away.predict(X), *clip)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        lam_h, lam_a = self.expected_goals(X)
        goals = np.arange(self.max_goals + 1)
        p_h = poisson.pmf(goals[None, :], lam_h[:, None])  # (n, G)
        p_a = poisson.pmf(goals[None, :], lam_a[:, None])
        grid = p_h[:, :, None] * p_a[:, None, :]           # (n, home goals, away goals)
        home = np.tril(np.ones((len(goals),) * 2), k=-1)   # i > j
        draw = np.eye(len(goals))
        away = np.triu(np.ones((len(goals),) * 2), k=1)    # i < j
        proba = np.stack([(grid * m).sum(axis=(1, 2)) for m in (away, draw, home)], axis=1)
        return proba / proba.sum(axis=1, keepdims=True)


def build_model(name: str, params: dict) -> Any:
    """Construct an unfitted model by name with the given hyperparameters."""
    cfg = load_config()["models"]
    seed = cfg["random_state"]
    if name == "dummy":
        return SklearnClassifier(DummyClassifier(strategy="prior"))
    if name in {"logreg", "logreg_elo_only"}:
        return SklearnClassifier(
            Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(alpha=params["alpha"], max_iter=5000,
                                             random_state=seed)),
            ])
        )
    if name == "xgboost":
        # XGBoost handles NaN natively (learns a default split direction).
        return SklearnClassifier(
            XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                          tree_method="hist", random_state=seed, n_jobs=4,
                          **cfg["xgboost_fixed"], **params)
        )
    if name == "poisson":
        return PoissonOutcomeModel(alpha=params["alpha"], max_goals=cfg["poisson_max_goals"])
    raise ValueError(f"Unknown model {name!r}")
