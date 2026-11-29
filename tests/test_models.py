"""TCN-P and TCN-EVF (mesqsim/learn/models.py): sizes, causality, the turned-pod equivariance, the wrapper's contract.
Synthetic inputs only; skips without torch."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
models = pytest.importorskip("mesqsim.learn.models")


def _turn_pod(x, gamma):
    """Turn every sequence's pod by gamma about the phone's up: its two phone-relative columns rotate (Rodrigues)."""
    g, y = x[:, 8:11], x.clone()
    for sl in (slice(16, 19), slice(19, 22)):
        a = x[:, sl]
        y[:, sl] = (a * math.cos(gamma) + torch.linalg.cross(g, a, dim=1) * math.sin(gamma)
                    + g * (g * a).sum(1, keepdim=True) * (1 - math.cos(gamma)))
    return y


def _inputs(n=2, t=200, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(n, 37, t)
    x[:, 8:11] = torch.nn.functional.normalize(x[:, 8:11] + torch.tensor([0, 0, 3.0]).view(1, 3, 1), dim=1)
    return x


def test_parameter_counts():
    assert sum(p.numel() for p in models.PodTCN().parameters()) == 145_667
    assert sum(p.numel() for p in models.TCNEVF().parameters()) == 146_184


@pytest.mark.parametrize("gamma_deg", [30.0, 90.0, 180.0])
def test_tcnevf_turns_with_one_pod(gamma_deg):
    net = models.TCNEVF().eval()
    x = _inputs()
    with torch.no_grad():
        o, o2 = net(x), net(_turn_pod(x, math.radians(gamma_deg)))
    d = torch.atan2(o2[:, 1], o2[:, 0]) - torch.atan2(o[:, 1], o[:, 0]) + math.radians(gamma_deg)
    d = torch.remainder(d + math.pi, 2 * math.pi) - math.pi
    assert d.abs().max() < math.radians(0.01)
    assert (o2[:, 2] - o[:, 2]).abs().max() < 1e-3


@pytest.mark.parametrize("net", [models.PodTCN, models.TCNEVF])
def test_causal(net):
    m = net().eval()
    x = _inputs(t=300)
    x2 = x.clone()
    x2[..., 150:] = torch.randn(2, 37, 150)
    with torch.no_grad():
        assert torch.allclose(m(x)[..., :150], m(x2)[..., :150], atol=1e-6)


def test_heading_evidence_recovers_eps_for_a_rigid_pair():
    eps = 0.7
    c, s = math.cos(-eps), math.sin(-eps)
    x = torch.zeros(1, 37, 3)
    x[:, 8:11] = torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1)
    x[:, 11:14] = torch.tensor([0.3, -1.2, 0.4]).view(1, 3, 1)
    x[:, 3:6] = x[:, 11:14]
    x[:, 16:19] = torch.tensor([c, s, 0.0]).view(1, 3, 1)
    x[:, 19:22] = torch.tensor([-s, c, 0.0]).view(1, 3, 1)
    z = models.heading_evidence(x).z[0, 0, :, 0]
    assert abs(math.atan2(float(z[1]), float(z[0])) - eps) < 1e-5


def test_vm_scan_matches_its_unrolled_sum():
    g = torch.Generator().manual_seed(0)
    e, lam = torch.randn(2, 2, 20, generator=g), torch.rand(2, 20, generator=g)
    h = models.vm_scan(e, lam)
    t = 13
    want = sum(torch.prod(lam[:, s + 1: t + 1], dim=1)[:, None] * e[..., s] for s in range(t + 1))
    assert torch.allclose(h[..., t], want, atol=1e-5)


def test_soft_clamp_stays_in_range_and_keeps_a_gradient():
    x = torch.tensor([-30.0, 3.5, 30.0], requires_grad=True)
    y = models.soft_clamp(x, -5.0, 12.0)
    y.sum().backward()
    assert y.min() > -5.0 and y.max() < 12.0 and (x.grad > 0).all()


@pytest.mark.parametrize("cls", [models.TCNP, models.TCNEVFP])
def test_the_wrappers_meet_the_contract(cls, tmp_path):
    from mesqsim.learn.contract import SessionInputs, causality_error, check_prediction

    torch.manual_seed(0)
    ck = tmp_path / "w.pt"
    torch.save({"state_dict": models.build_network(cls.kind).state_dict()}, ck)
    model = cls(checkpoint=ck, device="cpu")
    rng = np.random.default_rng(0)
    t = 90
    inputs = SessionInputs(np.arange(t) / 32.0, rng.normal(size=(t, 15, 8)).astype(np.float32),
                           rng.normal(size=(t, 14, 6)).astype(np.float32), rng.normal(size=(t, 8)).astype(np.float32),
                           rng.normal(size=(t, 15, 6)).astype(np.float32), np.full((t, 15), 2, np.uint8),
                           np.full(t, 2, np.uint8))
    pred = model.predict(inputs)
    check_prediction(model, inputs, pred)
    assert causality_error(model, inputs, [30, 60]) < 1e-4  # float32 rounding of different lengths, not a leak
