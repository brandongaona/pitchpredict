"""Enhanced model: core probabilities adjusted by FPL advanced statistics.

Advanced stats (xG, possession) exist only from 2024-25, far too little data
to learn everything from scratch. So the enhanced model *starts from* the
core model's out-of-sample probabilities and only learns an adjustment:

    logit_k(x) = log p_core_k(x) + b_k + w_k . z(x)        (class 0 is the reference: b_0 = w_0 = 0)
    p_k(x)     = softmax(logit(x))_k

z are standardized advanced features (missing -> 0 = "no adjustment").
The core log-probabilities enter as a fixed *offset*: only b and w are
learned, with an L2 penalty (alpha / 2) * ||w||^2 on w. As alpha grows the
model falls back to the (intercept-recalibrated) core model, so a large
penalty is a safe default when the advanced features carry no signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

N_CLASSES = 3


class OffsetMultinomialLogit:
    """Multinomial logistic regression with a fixed per-class offset."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha

    def _unpack(self, theta: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
        b = np.concatenate([[0.0], theta[: N_CLASSES - 1]])
        w = np.vstack([np.zeros(d), theta[N_CLASSES - 1 :].reshape(N_CLASSES - 1, d)])
        return b, w

    def fit(self, offset: np.ndarray, z: np.ndarray, y: np.ndarray) -> OffsetMultinomialLogit:
        n, d = z.shape
        onehot = np.eye(N_CLASSES)[y]

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b, w = self._unpack(theta, d)
            logp = log_softmax(offset + b + z @ w.T, axis=1)
            nll = -np.sum(onehot * logp) / n
            loss = nll + 0.5 * self.alpha * np.sum(w**2) / n
            resid = (np.exp(logp) - onehot) / n  # d(nll)/d(logits)
            grad_b = resid.sum(axis=0)[1:]
            grad_w = (resid.T @ z)[1:] + self.alpha * w[1:] / n
            return loss, np.concatenate([grad_b, grad_w.ravel()])

        theta0 = np.zeros((N_CLASSES - 1) * (1 + d))
        # Tight tolerances: with a large alpha the default stopping rule can
        # quit before the (unpenalised) intercepts have converged.
        result = minimize(
            objective,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 10_000},
        )
        if not result.success:
            raise RuntimeError(f"Enhanced model did not converge: {result.message}")
        self.b_, self.w_ = self._unpack(result.x, d)
        return self

    def predict_proba(self, offset: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.exp(log_softmax(offset + self.b_ + z @ self.w_.T, axis=1))


class StackedEnhancedModel:
    """Core model + offset logit on standardized advanced features."""

    def __init__(self, base_model, features: list[str], alpha: float) -> None:
        self.base_model = base_model  # already fitted, never refit here
        self.features = features
        self.alpha = alpha

    def _z(self, frame: pd.DataFrame) -> np.ndarray:
        z = (frame[self.features].astype(float) - self.mean_) / self.std_
        return z.fillna(0.0).to_numpy()

    def _offset(self, X_core: pd.DataFrame) -> np.ndarray:
        return np.log(np.clip(self.base_model.predict_proba(X_core), 1e-12, None))

    def fit(self, X_core: pd.DataFrame, frame: pd.DataFrame) -> StackedEnhancedModel:
        adv = frame[self.features].astype(float)
        self.mean_ = adv.mean()
        self.std_ = adv.std(ddof=0).replace(0, 1.0).fillna(1.0)
        self.logit_ = OffsetMultinomialLogit(self.alpha).fit(
            self._offset(X_core), self._z(frame), frame["target"].to_numpy(dtype=int)
        )
        return self

    def predict_proba(self, X_core: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
        return self.logit_.predict_proba(self._offset(X_core), self._z(frame))
