import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from scipy.special import log_softmax

from src.models.data import core_feature_list, expanding_folds
from src.models.enhanced import OffsetMultinomialLogit, StackedEnhancedModel
from src.models.estimators import PoissonOutcomeModel, build_model, proba_in_class_order
from src.models.metrics import (
    check_proba,
    evaluate,
    market_probabilities,
    multiclass_brier,
    ranked_probability_score,
)
from src.models.train import assert_no_test_rows


# --------------------------------------------------------- class order ---- #
class _FakeModel:
    def __init__(self, classes, proba):
        self.classes_ = np.array(classes)
        self._proba = np.array(proba, dtype=float)

    def predict_proba(self, X):
        return self._proba


def test_probabilities_reordered_using_classes_attribute():
    fake = _FakeModel([2, 0, 1], [[0.6, 0.1, 0.3]])  # home, away, draw
    out = proba_in_class_order(fake, pd.DataFrame({"x": [0]}))
    np.testing.assert_allclose(out, [[0.1, 0.3, 0.6]])  # away, draw, home


def test_class_missing_from_training_gets_zero_column():
    fake = _FakeModel([0, 2], [[0.25, 0.75]])
    out = proba_in_class_order(fake, pd.DataFrame({"x": [0]}))
    np.testing.assert_allclose(out, [[0.25, 0.0, 0.75]])


# ------------------------------------------------------------- metrics ---- #
def test_metric_reference_values():
    y = np.array([0, 1, 2])
    uniform = np.full((3, 3), 1 / 3)
    assert evaluate(y, uniform)["log_loss"] == pytest.approx(math.log(3))
    assert multiclass_brier(y, uniform) == pytest.approx(2 / 3)
    perfect = np.eye(3)
    assert multiclass_brier(y, perfect) == 0
    assert ranked_probability_score(y, perfect) == 0


def test_rps_rewards_near_misses():
    """Home win: predicting a draw is closer than predicting an away win."""
    y = np.array([2])
    draw = np.array([[0.0, 1.0, 0.0]])
    away = np.array([[1.0, 0.0, 0.0]])
    assert ranked_probability_score(y, draw) < ranked_probability_score(y, away)
    # Brier cannot tell them apart.
    assert multiclass_brier(y, draw) == multiclass_brier(y, away)


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        check_proba(np.array([[0.5, 0.5, 0.5]]))
    with pytest.raises(ValueError):
        check_proba(np.array([[0.5, 0.5]]))


def test_market_probabilities_remove_margin():
    odds = pd.DataFrame({"odds_avg_away": [4.0], "odds_avg_draw": [3.5], "odds_avg_home": [2.0]})
    p = market_probabilities(odds)
    assert p.sum() == pytest.approx(1)
    raw = np.array([1 / 4, 1 / 3.5, 1 / 2])
    np.testing.assert_allclose(p[0], raw / raw.sum())


# ------------------------------------------------------------- poisson ---- #
def test_poisson_outcome_probabilities():
    model = PoissonOutcomeModel(alpha=1.0, max_goals=10)
    X = pd.DataFrame({"x": [0, 1]})
    model.expected_goals = lambda X: (np.array([1.3, 2.5]), np.array([1.3, 0.8]))
    p = model.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert p[0, 0] == pytest.approx(p[0, 2])  # equal rates -> symmetric
    assert p[1, 2] > p[1, 0]  # stronger home attack
    # Draw probability for equal rates matches the closed form sum_k pmf(k)^2.
    from scipy.stats import poisson

    k = np.arange(11)
    expected_draw = np.sum(poisson.pmf(k, 1.3) ** 2)
    assert p[0, 1] == pytest.approx(expected_draw / poisson.cdf(10, 1.3) ** 2, rel=1e-6)


def _toy_frame(n=240, seed=0):
    rng = np.random.default_rng(seed)
    strength = rng.normal(size=n)
    hg = rng.poisson(np.exp(0.3 + 0.4 * strength))
    ag = rng.poisson(np.exp(0.1 - 0.4 * strength))
    target = np.where(hg > ag, 2, np.where(hg == ag, 1, 0))
    return pd.DataFrame(
        {
            "strength": strength,
            "noise": rng.normal(size=n),
            "home_goals": hg,
            "away_goals": ag,
            "target": target,
        }
    )


@pytest.mark.parametrize(
    "name,params",
    [
        ("dummy", {}),
        ("logreg", {"alpha": 10}),
        ("poisson", {"alpha": 1.0}),
        ("xgboost", {"max_depth": 2, "n_estimators": 30, "learning_rate": 0.1}),
    ],
)
def test_every_model_returns_valid_ordered_probabilities(name, params):
    df = _toy_frame()
    X = df[["strength", "noise"]].copy()
    X.loc[::7, "noise"] = np.nan  # models must cope with missing values
    model = build_model(name, params).fit(X, df)
    proba = model.predict_proba(X)
    check_proba(proba)
    if name != "dummy":
        # Higher home strength -> higher home-win probability (column 2).
        assert np.corrcoef(df["strength"], proba[:, 2])[0, 1] > 0.5


# ------------------------------------------------------------- enhanced --- #
def test_offset_logit_gradient_is_correct():
    rng = np.random.default_rng(0)
    n, d = 50, 3
    offset = log_softmax(rng.normal(size=(n, 3)), axis=1)
    z = rng.normal(size=(n, d))
    y = rng.integers(0, 3, n)
    model = OffsetMultinomialLogit(alpha=2.0)
    onehot = np.eye(3)[y]

    def loss(theta):
        b, w = model._unpack(theta, d)
        logp = log_softmax(offset + b + z @ w.T, axis=1)
        return -np.sum(onehot * logp) / n + 0.5 * 2.0 * np.sum(w**2) / n

    def grad(theta):
        b, w = model._unpack(theta, d)
        resid = (np.exp(log_softmax(offset + b + z @ w.T, axis=1)) - onehot) / n
        return np.concatenate([resid.sum(0)[1:], ((resid.T @ z)[1:] + 2.0 * w[1:] / n).ravel()])

    theta = rng.normal(size=2 * (1 + d))
    assert check_grad(loss, grad, theta) < 1e-5


def test_offset_logit_large_penalty_falls_back_to_base():
    rng = np.random.default_rng(1)
    n = 400
    base = np.tile([0.3, 0.25, 0.45], (n, 1))
    y = rng.choice(3, size=n, p=[0.3, 0.25, 0.45])
    z = rng.normal(size=(n, 2))
    model = OffsetMultinomialLogit(alpha=1e5).fit(np.log(base), z, y)
    assert np.abs(model.w_).max() < 1e-3
    np.testing.assert_allclose(
        model.predict_proba(np.log(base), z).mean(0), np.bincount(y, minlength=3) / n, atol=0.02
    )


def test_offset_logit_learns_informative_feature():
    rng = np.random.default_rng(2)
    n = 3000
    z = rng.normal(size=(n, 1))
    logits = np.column_stack([np.zeros(n), np.zeros(n), 1.5 * z[:, 0]])
    p = np.exp(log_softmax(logits, axis=1))
    y = np.array([rng.choice(3, p=row) for row in p])
    uniform = np.log(np.full((n, 3), 1 / 3))
    model = OffsetMultinomialLogit(alpha=1.0).fit(uniform, z, y)
    assert model.w_[2, 0] == pytest.approx(1.5, abs=0.2)


def test_stacked_model_handles_missing_advanced_stats():
    df = _toy_frame()
    df["adv"] = df["strength"] + np.random.default_rng(3).normal(size=len(df))
    df.loc[:30, "adv"] = np.nan  # early-season rows without advanced history
    X = df[["strength"]]
    base = build_model("logreg", {"alpha": 10}).fit(X, df)
    model = StackedEnhancedModel(base, ["adv"], alpha=10).fit(X, df)
    proba = model.predict_proba(X, df)
    check_proba(proba)


# -------------------------------------------------------- splits/guards --- #
def test_expanding_folds_never_train_on_future():
    df = pd.DataFrame({"season_start_year": np.repeat(np.arange(2011, 2024), 3)})
    for season, train, valid in expanding_folds(df):
        assert train["season_start_year"].max() < season
        assert (valid["season_start_year"] == season).all()
        assert train["season_start_year"].min() == 2011


def test_test_season_rows_are_blocked():
    ok = pd.DataFrame({"season_start_year": [2021, 2023]})
    assert_no_test_rows(ok)
    with pytest.raises(RuntimeError):
        assert_no_test_rows(pd.DataFrame({"season_start_year": [2023, 2024]}))


def test_core_features_exclude_targets_odds_and_advanced(league):
    from src.features.build import build_features

    built = build_features(league)
    for col in ["home_goals", "away_goals", "odds_avg_home", "gameweek"]:
        built[col] = 1
    cols = core_feature_list(built)
    assert not [c for c in cols if c in {"home_goals", "away_goals", "gameweek", "target"}]
    assert not [c for c in cols if c.startswith("odds") or "xg" in c or "possession" in c]


# ------------------------------------------------ Dixon-Coles / time decay -- #
def _goal_frame(n=6000, lam=1.4, mu=1.1, rho=0.0, seed=0, start="2015-01-01"):
    """Goals sampled from the Dixon-Coles joint distribution with constant rates."""
    from scipy.stats import poisson as pois

    rng = np.random.default_rng(seed)
    g = np.arange(11)
    grid = pois.pmf(g, lam)[:, None] * pois.pmf(g, mu)[None, :]
    grid[0, 0] *= 1 - lam * mu * rho
    grid[0, 1] *= 1 + lam * rho
    grid[1, 0] *= 1 + mu * rho
    grid[1, 1] *= 1 - rho
    grid /= grid.sum()
    idx = rng.choice(grid.size, size=n, p=grid.ravel())
    frame = pd.DataFrame(
        {
            "noise": rng.normal(size=n),
            "home_goals": idx // 11,
            "away_goals": idx % 11,
            "cutoff_utc": pd.date_range(start, periods=n, freq="D", tz="UTC"),
        }
    )
    return frame


def test_dixon_coles_recovers_rho():
    frame = _goal_frame(n=20000, rho=-0.15)
    model = build_model("poisson", {"alpha": 1e-6, "dixon_coles": True}).fit(
        frame[["noise"]], frame
    )
    assert model.rho_ == pytest.approx(-0.15, abs=0.04)


def test_dixon_coles_raises_draw_probability_and_matrix_is_consistent():
    frame = _goal_frame(rho=-0.15)
    X = frame[["noise"]]
    plain = build_model("poisson", {"alpha": 1e-6}).fit(X, frame)
    dc = build_model("poisson", {"alpha": 1e-6, "dixon_coles": True}).fit(X, frame)
    assert dc.predict_proba(X)[:, 1].mean() > plain.predict_proba(X)[:, 1].mean()
    grid = dc.score_matrix(X[:5])
    np.testing.assert_allclose(grid.sum(axis=(1, 2)), 1.0)
    np.testing.assert_allclose(np.trace(grid, axis1=1, axis2=2), dc.predict_proba(X[:5])[:, 1])


def test_without_extensions_rho_is_zero_and_weights_are_one():
    frame = _goal_frame(n=500)
    model = build_model("poisson", {"alpha": 1.0}).fit(frame[["noise"]], frame)
    assert model.rho_ == 0.0
    np.testing.assert_array_equal(model.sample_weights(frame), np.ones(500))


def test_time_decay_halves_weight_every_halflife():
    frame = _goal_frame(n=731)
    model = build_model("poisson", {"alpha": 1.0, "halflife_days": 365})
    w = model.sample_weights(frame)
    assert w[-1] == pytest.approx(1.0)
    assert w[-366] == pytest.approx(0.5)
    assert w[0] == pytest.approx(0.25)


def test_time_decay_follows_a_trend():
    old = _goal_frame(n=3000, lam=1.8, seed=1, start="2010-01-01")
    new = _goal_frame(n=1000, lam=1.2, seed=2, start="2019-01-01")
    frame = pd.concat([old, new], ignore_index=True)
    X = frame[["noise"]]
    flat = build_model("poisson", {"alpha": 1e-6}).fit(X, frame)
    decayed = build_model("poisson", {"alpha": 1e-6, "halflife_days": 180}).fit(X, frame)
    recent = X.tail(100)
    assert abs(decayed.expected_goals(recent)[0].mean() - 1.2) < abs(
        flat.expected_goals(recent)[0].mean() - 1.2
    )
