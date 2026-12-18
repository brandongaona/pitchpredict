"""Probabilistic classification metrics for 3-way match outcomes.

All functions take ``y`` (labels 0/1/2) and ``proba`` with columns in the
canonical class order [away_win, draw, home_win].

* Log loss:  -(1/N) * sum_n log p[n, y_n]   (primary metric; rewards
  confident correct probabilities and heavily punishes confident mistakes)
* Brier:     (1/N) * sum_n sum_k (p[n,k] - 1{y_n = k})^2   (range 0..2)
* RPS:       ranked probability score; respects the ordering
             away < draw < home, so predicting "draw" when the home team
             wins is penalised less than predicting "away".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

from src.models.data import CLASSES


def _one_hot(y: np.ndarray) -> np.ndarray:
    return np.eye(len(CLASSES))[np.asarray(y, dtype=int)]


def check_proba(proba: np.ndarray) -> np.ndarray:
    """Validate shape, range and that rows sum to 1."""
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != len(CLASSES):
        raise ValueError(f"Expected (n, 3) probabilities, got {proba.shape}")
    if (proba < 0).any() or not np.allclose(proba.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Probabilities must be non-negative and sum to 1")
    return proba


def multiclass_brier(y: np.ndarray, proba: np.ndarray) -> float:
    return float(np.mean(np.sum((check_proba(proba) - _one_hot(y)) ** 2, axis=1)))


def ranked_probability_score(y: np.ndarray, proba: np.ndarray) -> float:
    cum_p = np.cumsum(check_proba(proba), axis=1)[:, :-1]
    cum_o = np.cumsum(_one_hot(y), axis=1)[:, :-1]
    return float(np.mean(np.sum((cum_p - cum_o) ** 2, axis=1) / (len(CLASSES) - 1)))


def evaluate(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Headline metrics for one set of predictions."""
    proba = check_proba(proba)
    pred = proba.argmax(axis=1)
    return {
        "n": int(len(y)),
        "log_loss": float(log_loss(y, proba, labels=CLASSES)),
        "brier": multiclass_brier(y, proba),
        "rps": ranked_probability_score(y, proba),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "draw_predicted_rate": float(np.mean(pred == 1)),
    }


def market_probabilities(df: pd.DataFrame) -> np.ndarray:
    """Bookmaker-implied probabilities [away, draw, home], margin removed.

    p_k = (1/o_k) / sum_j (1/o_j). Benchmark only, never a model input.
    """
    inverse = 1.0 / df[["odds_avg_away", "odds_avg_draw", "odds_avg_home"]].astype(float).to_numpy()
    return inverse / inverse.sum(axis=1, keepdims=True)
