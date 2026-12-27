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
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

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

    def fit(self, X: pd.DataFrame, frame: pd.DataFrame) -> SklearnClassifier:
        self.estimator.fit(X, frame["target"].to_numpy())
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return proba_in_class_order(self.estimator, X)


class PoissonOutcomeModel:
    """Two Poisson regressions (home goals, away goals) -> outcome probabilities.

    Goals are modelled as Poisson variables with means lambda_home(x) and
    lambda_away(x) (log link). The score matrix P(H = i, A = j) is summed into
        P(home win) = sum_{i > j},  P(draw) = sum_{i = j},  P(away win) = sum_{i < j}
    truncated at ``max_goals`` and renormalised.

    Two optional extensions (the "v2" production candidate):

    * ``halflife_days``: time-decay weights. A training match played d days
      before the newest training match gets weight 0.5 ** (d / halflife), so
      the model follows slow trends such as falling home advantage.
    * ``dixon_coles``: independence under-predicts low-scoring draws. Dixon &
      Coles (1997) multiply the four low scores by
          tau(0,0) = 1 - lam*mu*rho    tau(0,1) = 1 + lam*rho
          tau(1,0) = 1 + mu*rho        tau(1,1) = 1 - rho
      (lam, mu = home/away means). rho < 0 adds 0-0 and 1-1 draws and removes
      1-0 and 0-1. rho is fitted by (weighted) maximum likelihood after the
      two regressions: only tau depends on rho, so that is all it maximises.
    """

    # Log-link models can extrapolate to absurd rates on unusual inputs; no
    # Premier League side averages outside this range.
    MIN_RATE, MAX_RATE = 0.05, 6.0
    RHO_BOUNDS = (-0.3, 0.3)

    def __init__(
        self,
        alpha: float,
        max_goals: int,
        halflife_days: float | None = None,
        dixon_coles: bool = False,
    ) -> None:
        self.alpha = alpha
        self.max_goals = max_goals
        self.halflife_days = halflife_days
        self.dixon_coles = dixon_coles
        self.rho_ = 0.0
        self.home = make_pipeline(*_preprocessor(), PoissonRegressor(alpha=alpha, max_iter=1000))
        self.away = make_pipeline(*_preprocessor(), PoissonRegressor(alpha=alpha, max_iter=1000))

    def sample_weights(self, frame: pd.DataFrame) -> np.ndarray:
        """Exponential time-decay weights (all ones without a half-life)."""
        if self.halflife_days is None:
            return np.ones(len(frame))
        dates = pd.to_datetime(frame["cutoff_utc"])
        age_days = (dates.max() - dates).dt.total_seconds().to_numpy() / 86400.0
        return 0.5 ** (age_days / self.halflife_days)

    def fit(self, X: pd.DataFrame, frame: pd.DataFrame) -> PoissonOutcomeModel:
        w = self.sample_weights(frame)
        hg = frame["home_goals"].astype(float).to_numpy()
        ag = frame["away_goals"].astype(float).to_numpy()
        self.home.fit(X, hg, poissonregressor__sample_weight=w)
        self.away.fit(X, ag, poissonregressor__sample_weight=w)
        if self.dixon_coles:
            lam, mu = self.expected_goals(X)
            self.rho_ = self._fit_rho(lam, mu, hg.astype(int), ag.astype(int), w)
        return self

    @staticmethod
    def _tau(lam, mu, x, y, rho) -> np.ndarray:
        tau = np.ones(len(lam))
        tau = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, tau)
        tau = np.where((x == 0) & (y == 1), 1 + lam * rho, tau)
        tau = np.where((x == 1) & (y == 0), 1 + mu * rho, tau)
        tau = np.where((x == 1) & (y == 1), 1 - rho, tau)
        return np.clip(tau, 1e-10, None)

    def _fit_rho(self, lam, mu, x, y, w) -> float:
        def nll(rho: float) -> float:
            return -np.sum(w * np.log(self._tau(lam, mu, x, y, rho)))

        return float(minimize_scalar(nll, bounds=self.RHO_BOUNDS, method="bounded").x)

    def expected_goals(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        clip = (self.MIN_RATE, self.MAX_RATE)
        return np.clip(self.home.predict(X), *clip), np.clip(self.away.predict(X), *clip)

    def score_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """P(home goals = i, away goals = j), shape (n, G, G), rows sum to 1."""
        lam, mu = self.expected_goals(X)
        goals = np.arange(self.max_goals + 1)
        grid = (
            poisson.pmf(goals[None, :], lam[:, None])[:, :, None]
            * poisson.pmf(goals[None, :], mu[:, None])[:, None, :]
        )
        if self.dixon_coles:
            rho = self.rho_
            grid[:, 0, 0] *= np.clip(1 - lam * mu * rho, 1e-10, None)
            grid[:, 0, 1] *= np.clip(1 + lam * rho, 1e-10, None)
            grid[:, 1, 0] *= np.clip(1 + mu * rho, 1e-10, None)
            grid[:, 1, 1] *= np.clip(1 - rho, 1e-10, None)
        return grid / grid.sum(axis=(1, 2), keepdims=True)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        grid = self.score_matrix(X)
        n_goals = grid.shape[1]
        home = np.tril(np.ones((n_goals, n_goals)), k=-1)  # i > j
        draw = np.eye(n_goals)
        away = np.triu(np.ones((n_goals, n_goals)), k=1)  # i < j
        return np.stack([(grid * m).sum(axis=(1, 2)) for m in (away, draw, home)], axis=1)


def build_model(name: str, params: dict) -> Any:
    """Construct an unfitted model by name with the given hyperparameters."""
    cfg = load_config()["models"]
    seed = cfg["random_state"]
    if name == "dummy":
        return SklearnClassifier(DummyClassifier(strategy="prior"))
    if name in {"logreg", "logreg_elo_only"}:
        return SklearnClassifier(
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(alpha=params["alpha"], max_iter=5000, random_state=seed),
                    ),
                ]
            )
        )
    if name == "xgboost":
        # Imported here so that predicting never needs XGBoost installed.
        from xgboost import XGBClassifier

        # XGBoost handles NaN natively (learns a default split direction).
        return SklearnClassifier(
            XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=seed,
                n_jobs=4,
                **cfg["xgboost_fixed"],
                **params,
            )
        )
    if name == "poisson":
        return PoissonOutcomeModel(
            alpha=params["alpha"],
            max_goals=cfg["poisson_max_goals"],
            halflife_days=params.get("halflife_days"),
            dixon_coles=params.get("dixon_coles", False),
        )
    raise ValueError(f"Unknown model {name!r}")
