"""The evaluation of trained models (mesqsim/learn/evaluation.py): the kappa scale, coverage, selective risk and the
per-subject sums, on synthetic errors."""

import numpy as np
import pytest

from mesqsim.learn import evaluation as ev


def _vm_errors_deg(kappa: float, n: int, seed: int = 0) -> np.ndarray:
    from scipy.stats import vonmises

    return np.rad2deg(np.abs(vonmises.rvs(kappa, size=n, random_state=np.random.default_rng(seed))))


def test_the_kappa_scale_undoes_an_overconfident_model():
    err = _vm_errors_deg(5.0, 200_000)
    scale = ev.fit_kappa_scale(err.astype(np.float32), np.full(err.size, 20.0, np.float32))
    assert scale == pytest.approx(0.25, rel=0.03)  # claimed 20, true 5


def test_coverage_is_nominal_for_a_calibrated_kappa():
    err = _vm_errors_deg(5.0, 200_000)
    k = np.full(err.size, 5.0)
    assert ev.coverage(err, k, 0.68) == pytest.approx(0.68, abs=0.01)
    assert ev.coverage(err, k, 0.95) == pytest.approx(0.95, abs=0.01)


def test_selective_risk_keeps_the_confident_steps():
    err = np.array([1.0, 2.0, 50.0, 60.0])
    kappa = np.array([100.0, 90.0, 1.0, 0.5])
    s = ev.selective(err, kappa, fractions=(1.0, 0.5))
    assert s["50%"] == pytest.approx(1.5) and s["100%"] == pytest.approx(26.0)


def test_subject_sums():
    out = ev.subject_sums(np.array([1.0, 2.0, 4.0]), np.array([0, 0, 1]), ["a", "b", "c"])
    assert out == {"a": [3.0, 2], "b": [4.0, 1]}
