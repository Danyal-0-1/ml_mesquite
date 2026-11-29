"""The training loop (mesqsim/learn/train.py) beyond the kit: phases, the early switch, the schedule, saving.
CPU, synthetic, seconds. Skips without torch."""

import math

import pytest

torch = pytest.importorskip("torch")
train_mod = pytest.importorskip("mesqsim.learn.train")
models = pytest.importorskip("mesqsim.learn.models")


def _batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 25, 120, generator=g)
    return {"x": x, "theta": torch.atan2(x[:, 1], x[:, 0]), "mask": torch.ones(2, 120, dtype=torch.bool)}


def test_the_phases_switch_and_reset():
    torch.manual_seed(0)
    h = train_mod.train(models.TCN(25), [_batch()], [_batch()],
                        {"epochs": 4, "cos_epochs": 2, "lr": 3e-3, "seed": 0, "val_every": 1})
    assert [r["phase"] for r in h] == ["cos", "cos", "nll", "nll"]
    assert h[2]["best"] == h[2]["val_nll"]  # the first NLL check is the best of its phase


def test_patience_in_the_cos_phase_moves_on_to_the_nll():
    torch.manual_seed(0)
    h = train_mod.train(models.TCN(25), [_batch()], [_batch()],
                        {"epochs": 30, "cos_epochs": 25, "lr": 0.0, "seed": 0, "val_every": 1, "patience": 2})
    phases = [r["phase"] for r in h]
    assert "nll" in phases and phases.index("nll") < 25  # a frozen model stops improving at once


def test_the_cosine_schedule():
    assert train_mod.lr_factor(0, 1000, 100, 0.02) == pytest.approx(0.01)
    assert train_mod.lr_factor(100, 1000, 100, 0.02) == pytest.approx(1.0)
    assert train_mod.lr_factor(1000, 1000, 100, 0.02) == pytest.approx(0.02)
    assert train_mod.lr_factor(550, 1000, 100, 0.02) == pytest.approx(0.02 + 0.98 * 0.5)


def test_weights_never_go_into_the_repository():
    from mesqsim.paths import REPO_ROOT

    with pytest.raises(ValueError):
        train_mod.save_checkpoint(REPO_ROOT / "w.pt", {}, {}, [])


def test_a_nan_loss_stops_the_run():
    b = _batch()
    b["x"][0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        train_mod.train(models.TCN(25), [b], [b], {"epochs": 1, "lr": 1e-3, "seed": 0})


def test_checkpoints_per_phase_and_history(tmp_path):
    torch.manual_seed(0)
    out = tmp_path / "run.pt"
    train_mod.train(models.TCN(25), [_batch()], [_batch()],
                    {"epochs": 3, "cos_epochs": 1, "lr": 3e-3, "seed": 0, "val_every": 1, "save_to": str(out)})
    assert out.is_file() and (tmp_path / "run_cos.pt").is_file() and (tmp_path / "run.history.json").is_file()
    assert math.isfinite(torch.load(out)["history"][-1]["val_nll"])


def test_the_scaled_nll_finds_the_right_scale():
    import numpy as np
    from scipy.stats import vonmises

    err = np.abs(vonmises.rvs(5.0, size=100_000, random_state=np.random.default_rng(0)))
    scale, nll = train_mod.scaled_nll(err, np.full(err.size, 20.0))
    assert scale == pytest.approx(0.25, rel=0.05)  # claimed 20, true 5
    assert nll < train_mod.scaled_nll(err, np.full(err.size, 20.0), max_cells=10)[1] + 1.0


def test_selection_by_the_scaled_nll(tmp_path):
    torch.manual_seed(0)
    h = train_mod.train(models.TCN(25), [_batch()], [_batch()],
                        {"epochs": 3, "cos_epochs": 1, "lr": 3e-3, "seed": 0, "val_every": 1, "select": "nll_scaled",
                         "save_to": str(tmp_path / "r.pt")})
    nll_rows = [r for r in h if r["phase"] == "nll"]
    assert nll_rows[0]["best"] == nll_rows[0]["val_nll_scaled"] and (tmp_path / "r_last.pt").is_file()


def test_bfloat16_autocast_trains():
    torch.manual_seed(0)
    h = train_mod.train(models.PodTCN(25), [_batch()], [_batch()],
                        {"epochs": 3, "cos_epochs": 1, "lr": 3e-3, "seed": 0, "val_every": 1, "amp": True})
    assert all(math.isfinite(r["val_nll"]) for r in h) and h[-1]["val_cos"] < h[0]["val_cos"] + 0.5
