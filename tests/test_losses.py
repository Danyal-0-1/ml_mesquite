"""The losses (mesqsim/learn/loss.py) beyond the kit: masking, float32, calibration. Skips without torch."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
loss = pytest.importorskip("mesqsim.learn.loss")


def test_an_infinite_kappa_in_an_unscored_cell_changes_nothing():
    lk = torch.tensor([[[0.0], [200.0]]], requires_grad=True)
    cs = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    out = loss.von_mises_nll(cs, lk, torch.zeros(1, 2), torch.tensor([[True, False]]))
    out.backward()
    assert torch.isfinite(out) and torch.isfinite(lk.grad).all()


def test_float32_is_exact_for_small_errors():
    got = loss.one_minus_cos(torch.tensor([1.0, 0.0]), torch.tensor(1e-3)).item()
    assert abs(got - (1 - math.cos(1e-3))) < 1e-12


def test_the_best_kappa_is_calibrated():
    from scipy.stats import vonmises

    d = torch.tensor(vonmises.rvs(5.0, size=50_000, random_state=np.random.default_rng(0)))
    cs = torch.tensor([[1.0, 0.0]], dtype=torch.float64).expand(len(d), 2)[None]
    mask = torch.ones(1, len(d), dtype=torch.bool)
    grid = torch.linspace(math.log(2.0), math.log(12.0), 401, dtype=torch.float64)
    nll = [loss.von_mises_nll(cs, torch.full((1, len(d), 1), float(g), dtype=torch.float64), d[None], mask).item()
           for g in grid]
    assert abs(math.exp(grid[int(np.argmin(nll))]) - 5.0) < 0.15


def test_empty_masks_and_scale_invariance():
    cs, th = torch.randn(2, 5, 2), torch.rand(2, 5)
    none = torch.zeros(2, 5, dtype=torch.bool)
    assert loss.cos_loss(cs, th, none).item() == 0.0
    allm = torch.ones(2, 5, dtype=torch.bool)
    assert torch.allclose(loss.cos_loss(3 * cs, th, allm), loss.cos_loss(cs, th, allm))
