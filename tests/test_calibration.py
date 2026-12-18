import sys

import numpy as np
import pytest
from scipy.special import softmax

from src.models.calibration import (
    VectorScaling,
    expected_calibration_error,
    paired_bootstrap,
    per_match_log_loss,
    reliability_table,
)


def _sample(n=6000, sharpness=1.0, seed=0):
    """Outcomes drawn from true probabilities; predictions distorted by `sharpness`."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=1.0, size=(n, 3))
    true = softmax(logits, axis=1)
    y = np.array([rng.choice(3, p=p) for p in true])
    predicted = softmax(logits * sharpness, axis=1)
    return true, predicted, y


def test_calibrated_predictions_have_small_ece():
    true, _, y = _sample()
    assert max(expected_calibration_error(true, y).values()) < 0.03


def test_overconfident_predictions_detected_and_fixed_by_vector_scaling():
    true, overconfident, y = _sample(sharpness=2.0)
    before = max(expected_calibration_error(overconfident, y).values())
    cal = VectorScaling().fit(overconfident, y)
    assert cal.a_ == pytest.approx(0.5, abs=0.1)  # undoes the 2x sharpening
    after = max(expected_calibration_error(cal.transform(overconfident), y).values())
    assert after < before / 2


def test_vector_scaling_on_calibrated_input_is_near_identity():
    true, _, y = _sample(seed=3)
    cal = VectorScaling().fit(true, y)
    assert cal.a_ == pytest.approx(1.0, abs=0.1)
    np.testing.assert_allclose(cal.b_, 0, atol=0.1)


def test_reliability_bins_cover_all_matches():
    true, _, y = _sample(n=1000)
    table = reliability_table(true, y, n_bins=10)
    assert table.groupby("outcome")["n"].sum().eq(1000).all()


def test_paired_bootstrap_detects_consistent_small_improvement():
    rng = np.random.default_rng(0)
    base = rng.exponential(1.0, size=2000)
    better = base - 0.01 + rng.normal(scale=0.005, size=2000)
    result = paired_bootstrap(better, base)
    assert result["ci_high"] < 0 and result["p_a_better"] > 0.99
    same = paired_bootstrap(base, base)
    assert same["mean_diff"] == 0


def test_per_match_log_loss():
    proba = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
    np.testing.assert_allclose(per_match_log_loss(proba, np.array([2, 0])),
                               [-np.log(0.5), -np.log(0.6)])


def test_test_evaluation_refuses_without_confirmation(monkeypatch):
    from src.models import test_eval
    monkeypatch.setattr(sys, "argv", ["test_eval"])
    with pytest.raises(SystemExit, match="--confirm"):
        test_eval.main()
