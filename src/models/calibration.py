"""Calibration tools: reliability tables, ECE, vector scaling, paired bootstrap.

A model is *calibrated* if, among matches where it says "60% home win",
the home team wins about 60% of the time.

Vector scaling (a multiclass generalisation of temperature scaling):

    logit_k = a * log p_k + b_k        (b_0 = 0),   p'_k = softmax(logit)_k

a < 1 softens over-confident probabilities, a > 1 sharpens them, and b
shifts the base rates (e.g. the draw rate). Only 3 parameters, so it can be
fitted on a modest amount of held-out data without overfitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

from src.config import PROJECT_ROOT, project_path
from src.models.data import CLASS_NAMES


class VectorScaling:
    """3-parameter multiclass calibrator fitted by maximum likelihood."""

    def fit(self, proba: np.ndarray, y: np.ndarray) -> VectorScaling:
        logp = np.log(np.clip(proba, 1e-12, None))
        onehot = np.eye(3)[np.asarray(y, dtype=int)]

        def nll(theta: np.ndarray) -> float:
            a, b = theta[0], np.concatenate([[0.0], theta[1:]])
            return -np.mean(np.sum(onehot * log_softmax(a * logp + b, axis=1), axis=1))

        result = minimize(
            nll,
            np.array([1.0, 0.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(0.05, 20.0), (None, None), (None, None)],
        )
        self.a_, self.b_ = float(result.x[0]), np.concatenate([[0.0], result.x[1:]])
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        logp = np.log(np.clip(proba, 1e-12, None))
        return np.exp(log_softmax(self.a_ * logp + self.b_, axis=1))


def reliability_table(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Per class: mean predicted probability vs observed frequency, by bin.

    Bins are quantiles of the predicted probability, so every bin has about
    the same number of matches (equal-width bins would leave the extremes
    nearly empty).
    """
    rows = []
    y = np.asarray(y, dtype=int)
    for k, name in enumerate(CLASS_NAMES):
        p = proba[:, k]
        bins = pd.qcut(p, q=n_bins, duplicates="drop")
        frame = pd.DataFrame({"p": p, "hit": (y == k).astype(float), "bin": bins})
        grouped = frame.groupby("bin", observed=True).agg(
            mean_predicted=("p", "mean"), observed=("hit", "mean"), n=("p", "size")
        )
        grouped["outcome"] = name
        rows.append(grouped.reset_index(drop=True))
    return pd.concat(rows, ignore_index=True)


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    """ECE per class: sum over bins of (n_bin/N) * |observed - predicted|."""
    table = reliability_table(proba, y, n_bins)
    out = {}
    for name, group in table.groupby("outcome"):
        w = group["n"] / group["n"].sum()
        out[name] = float((w * (group["observed"] - group["mean_predicted"]).abs()).sum())
    return out


def ece_noise_test(
    proba: np.ndarray, y: np.ndarray, n_bins: int = 10, n_sim: int = 2000, seed: int = 42
) -> pd.DataFrame:
    """Is the ECE larger than chance alone would give?

    ECE is never 0 in a finite sample, even for perfect probabilities. So
    outcomes are simulated from the predicted probabilities themselves (a
    perfectly calibrated world) and the observed ECE is compared with them.
    ``p_value`` is the share of simulations with an ECE at least as large.
    """
    rng = np.random.default_rng(seed)
    observed = expected_calibration_error(proba, y, n_bins)
    drawn = (rng.random((n_sim, len(proba), 1)) > proba.cumsum(axis=1)[None, :, :2]).sum(axis=2)
    rows = []
    for k, name in enumerate(CLASS_NAMES):
        p = proba[:, k]
        bins = pd.qcut(p, q=n_bins, duplicates="drop").codes
        member = np.eye(bins.max() + 1)[bins]
        gaps = ((drawn == k) - p) @ member  # (n_sim, bins): sum of residuals
        simulated = np.abs(gaps).sum(axis=1) / len(p)
        rows.append(
            {
                "outcome": name,
                "mean_predicted": float(p.mean()),
                "observed_rate": float(np.mean(np.asarray(y) == k)),
                "ece": observed[name],
                "ece_if_calibrated": float(simulated.mean()),
                "p_value": float(np.mean(simulated >= observed[name])),
            }
        )
    return pd.DataFrame(rows)


def per_match_log_loss(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-log p(actual outcome) for every match."""
    return -np.log(np.clip(proba[np.arange(len(y)), np.asarray(y, dtype=int)], 1e-15, None))


def paired_bootstrap(
    loss_a: np.ndarray, loss_b: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> dict:
    """Bootstrap CI for mean(loss_a - loss_b) on the SAME matches.

    Pairing removes match-to-match difficulty (both models face the same
    games), so it detects much smaller differences than comparing two
    independent averages. Negative = model A is better.
    """
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p_a_better": float(np.mean(means < 0)),
    }


def main() -> None:
    """Calibration audit of predictions already saved by evaluate and test_eval.

    Reads files only: no model is fitted and no test evaluation is repeated.
    """
    folder = PROJECT_ROOT / "models" / "evaluation"
    frames = []
    for period, name in [
        ("2018-2024 out-of-sample", "oos_predictions"),
        ("2024-2026 test", "test_predictions"),
    ]:
        preds = pd.read_parquet(folder / f"{name}.parquet")
        for model in ("ensemble", "poisson", "market"):
            p = preds[preds["model"] == model]
            table = ece_noise_test(
                p[["p_away", "p_draw", "p_home"]].to_numpy(), p["target"].to_numpy()
            )
            table.insert(0, "model", model)
            table.insert(0, "period", period)
            frames.append(table)
    out = pd.concat(frames, ignore_index=True)
    out.round(4).to_csv(project_path("reports") / "models" / "calibration_audit.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
