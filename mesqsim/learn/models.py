"""TCN-P, TCN-EVF and their scoring wrappers (Step 3 brief §7.2; docs/step_3/step3_simulation_explanation/).

* :class:`TCN`: the reference temporal convolutional network, (N, C_in, T) -> (N, out_features, T), causal; the kit
  (tests/test_model_kit.py) pins its signature, its parameter counts and its receptive field of 253 steps.
* :class:`PodTCN`: TCN-P as trained: ``TCN(37)`` with log kappa softly bounded (LESSON_7_THE_TRAINING_LOOP.md §4.0).
* :class:`TCNEVF`: equivariant heading evidence weighted by an invariant TCN and integrated by a learned von Mises
  filter (LESSON_4_5_THE_MODEL.md §3-§4.6), (N, 37, T) -> (N, 3, T).
* :class:`TCNP` and :class:`TCNEVFP`: contract wrappers (:mod:`mesqsim.learn.contract`) that load trained weights,
  for ``python -m mesqsim score-model --model mesqsim.learn.models:TCNP``.

The networks return (N, 3, T): an unnormalised (cos, sin) of the estimate and log kappa. No network reads a label
(CLAUDE.md rule 8); the wrappers build their inputs with the loader's own :func:`mesqsim.learn.loader.pod_inputs`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..conventions import wrap_rad
from ..paths import output_dir
from .contract import Prediction, SessionInputs
from .loader import N_INPUTS, pod_inputs

__all__ = ["LOG_KAPPA_RANGE", "N_EVIDENCE", "N_CONTEXT", "UNCERTAIN_KAPPA", "CausalConv1d", "TemporalBlock", "TCN",
           "soft_clamp", "PodTCN", "cmul", "conj", "Evidence", "heading_evidence", "vm_scan", "TCNEVF",
           "build_network", "PodModel", "TCNP", "TCNEVFP"]

LOG_KAPPA_RANGE = (-5.0, 12.0)
"""The range of log kappa: kappa from 0.0067 to 1.6e5 (assumption; configs/twin.yaml, learning: comments)."""
N_EVIDENCE = 3   # rate, pose (pod x axis), pose (pod y axis)
N_CONTEXT = 38   # x_pod 8, x_phone 8, one-hot 15, log1p |evidence| 3, rate-pose cross terms 2 x 2
UNCERTAIN_KAPPA = 4.0
"""The wrappers flag a step uncertain below this kappa, about 29 degrees of spread (assumption; LEARN_THE_MODEL)."""


# --------------------------------------------------------------------------------------------- the reference TCN
class CausalConv1d(nn.Module):
    """A 1-D convolution that never looks ahead: (N, C_in, T) -> (N, C_out, T), left padding (k - 1) * d."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (self.left, 0)))


class TemporalBlock(nn.Module):
    """Two causal convolutions with ReLUs and a residual shortcut, 1x1 when the width changes."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(c_in, c_out, kernel_size, dilation)
        self.conv2 = CausalConv1d(c_out, c_out, kernel_size, dilation)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        y = F.relu(self.conv1(x))
        y = F.relu(self.conv2(y))
        return F.relu(y + self.skip(x))


class TCN(nn.Module):
    """The reference TCN of Step 3 brief §7.2: (N, C_in, T) -> (N, out_features, T), causal."""

    def __init__(self, in_features: int, channels: int = 64, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32), out_features: int = 3) -> None:
        super().__init__()
        widths = [in_features, *[channels] * len(dilations)]
        self.blocks = nn.ModuleList(TemporalBlock(a, b, kernel_size, d)
                                    for a, b, d in zip(widths[:-1], widths[1:], dilations, strict=True))
        self.head = nn.Conv1d(channels, out_features, 1)
        self.receptive_field = 1 + sum(2 * (kernel_size - 1) * d for d in dilations)

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def soft_clamp(x: Tensor, lo: float, hi: float) -> Tensor:
    """A smooth clamp into (lo, hi): slope 1 at the middle, and a gradient that only fades towards the edges."""
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return mid + half * torch.tanh((x - mid) / half)


class PodTCN(nn.Module):
    """TCN-P as trained: the reference TCN on the 37 pod inputs, with log kappa softly bounded to LOG_KAPPA_RANGE.

    The bound is needed: unbounded, the log kappa channel drifts while only the cos loss trains, and the first NLL
    steps turn it into NaN (LESSON_7_THE_TRAINING_LOOP.md §3.2)."""

    def __init__(self, in_features: int = N_INPUTS, **kwargs) -> None:
        super().__init__()
        self.tcn = TCN(in_features, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        out = self.tcn(x)
        return torch.cat((out[:, :2], soft_clamp(out[:, 2:3], *LOG_KAPPA_RANGE)), dim=1)


# --------------------------------------------------------------------------------------------- TCN-EVF
def cmul(a: Tensor, b: Tensor, dim: int = -2) -> Tensor:
    """Complex product of real pairs stored along ``dim`` (size 2: real, imaginary)."""
    ar, ai = a.unbind(dim)
    br, bi = b.unbind(dim)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), dim=dim)


def conj(a: Tensor, dim: int = -2) -> Tensor:
    """Complex conjugate of real pairs stored along ``dim``."""
    re, im = a.unbind(dim)
    return torch.stack((re, -im), dim=dim)


class Evidence(NamedTuple):
    z: Tensor        # (N, 3, 2, T): rate, pose-x, pose-y; each turns by e^{-i gamma} when its pod turns by gamma
    context: Tensor  # (N, 38, T): unchanged by any heading turn


def heading_evidence(x: Tensor, eps: float = 1e-6) -> Evidence:
    """TCN-P's (N, 37, T) inputs -> the equivariant evidence and the invariant context. No parameters."""
    w, g, u = x[:, 3:6], x[:, 8:11], x[:, 11:14]          # pod rate (pod), phone up and rate (phone frame)
    c1, c2 = x[:, 16:19], x[:, 19:22]                     # the pod's x and y axes, seen from the phone
    c3 = torch.linalg.cross(c1, c2, dim=1)
    v = c1 * w[:, 0:1] + c2 * w[:, 1:2] + c3 * w[:, 2:3]  # the pod's rate, seen from the phone

    def perp(a: Tensor) -> Tensor:                         # the part of a perpendicular to the phone's up
        return a - (a * g).sum(1, keepdim=True) * g

    up, vp = perp(u), perp(v)
    rate = torch.stack(((up * vp).sum(1), (g * torch.linalg.cross(vp, up, dim=1)).sum(1)), dim=1)  # (N, 2, T)
    e_x = torch.zeros_like(g)
    e_x[:, 0] = 1.0                                        # the phone's own x axis
    r1 = perp(e_x)                                         # ... levelled: the reference direction
    r2 = torch.linalg.cross(g, r1, dim=1)

    def pose(a: Tensor) -> Tensor:                         # conj of a's horizontal direction in (r1, r2)
        ap = perp(a)
        return torch.stack(((ap * r1).sum(1), -(ap * r2).sum(1)), dim=1)

    z = torch.stack((rate, pose(c1), pose(c2)), dim=1)     # (N, 3, 2, T)
    mag = z.norm(dim=2)                                    # (N, 3, T), invariant
    cross = cmul(z[:, :1], conj(z[:, 1:]), dim=2) / (mag[:, :1, None] * mag[:, 1:, None] + eps)  # (N, 2, 2, T)
    context = torch.cat((x[:, 0:16], x[:, 22:37], torch.log1p(mag), cross.flatten(1, 2)), dim=1)  # (N, 38, T)
    return Evidence(z, context)


def vm_scan(e: Tensor, lam: Tensor) -> Tensor:
    """The causal resultant recursion h_t = lam_t * h_{t-1} + e_t with h_{-1} = 0: (N, 2, T), (N, T) -> (N, 2, T)."""
    h = e.new_zeros(e.shape[:2])
    out = []
    for t in range(e.shape[-1]):
        h = lam[:, t, None] * h + e[..., t]
        out.append(h)
    return torch.stack(out, dim=-1)


class TCNEVF(nn.Module):
    """TCN-EVF: heading evidence weighted by an invariant TCN and integrated by a learned von Mises filter.

    (N, 37, T) -> (N, 3, T): the resultant's two components (an unnormalised cos, sin) and log kappa, as TCN-P.
    """

    def __init__(self, channels: int = 64, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32), memory_steps: float = 100.0) -> None:
        super().__init__()
        self.context = TCN(N_CONTEXT, channels, kernel_size, dilations, out_features=2 * N_EVIDENCE + 1)
        self.log_scale = nn.Parameter(torch.zeros(()))
        with torch.no_grad():                              # start with lam = exp(-1/memory_steps)
            self.context.head.bias[-1].fill_(math.log(math.expm1(1.0 / memory_steps)))

    def forward(self, x: Tensor) -> Tensor:
        ev = heading_evidence(x)
        out = self.context(ev.context)                                         # (N, 7, T)
        gains = out[:, : 2 * N_EVIDENCE].unflatten(1, (N_EVIDENCE, 2))         # (N, 3, 2, T)
        lam = torch.exp(-F.softplus(out[:, -1]))                               # (N, T), in (0, 1)
        z = ev.z / (1.0 + ev.z.norm(dim=2, keepdim=True))                      # norm nonlinearity
        e = cmul(gains, z, dim=2).sum(1)                                       # (N, 2, T)
        if not self.training and e.device.type != "cpu":
            # Inference on a whole session: the scan is thousands of tiny steps, cheaper on the CPU than launched
            # one by one on a GPU. The same recursion, so the same numbers up to float rounding.
            h = vm_scan(e.cpu(), lam.cpu()).to(e.device)
        else:
            h = vm_scan(e, lam)
        log_kappa = (self.log_scale + torch.log(h.norm(dim=1, keepdim=True) + 1e-12)).clamp(*LOG_KAPPA_RANGE)
        return torch.cat((h, log_kappa), dim=1)


# --------------------------------------------------------------------------------------------- contract wrappers
def build_network(kind: str) -> nn.Module:
    """``"tcnp"`` -> :class:`PodTCN`; ``"evf"`` -> :class:`TCNEVF`."""
    if kind == "tcnp":
        return PodTCN()
    if kind == "evf":
        return TCNEVF()
    raise ValueError(f"build_network: kind must be 'tcnp' or 'evf', got {kind!r}")


def _default_device() -> torch.device:
    """``MESQ_DEVICE`` if set, else CUDA, else Apple's GPU (MPS), else the CPU."""
    if os.environ.get("MESQ_DEVICE"):
        return torch.device(os.environ["MESQ_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PodModel:
    """A per-pod network behind the contract (``target = "eps"``): whole-session, causal inference.

    The checkpoint is ``checkpoint``, else the environment variable ``env_var``, else ``$MESQ_OUTPUT_DIR/models/
    <default_name>``. A file ``<checkpoint stem>.calibration.json`` next to it, if present, holds a kappa scale fitted
    on the validation split (``{"kappa_scale": ...}``) and, optionally, the uncertain threshold.
    """

    target = "eps"
    kind = "tcnp"
    env_var = "MESQ_TCNP_WEIGHTS"
    default_name = "tcnp_part1_seed0.pt"

    def __init__(self, checkpoint: str | Path | None = None, device: str | torch.device | None = None,
                 calibrate: bool = True) -> None:
        from .train import load_checkpoint

        path = Path(checkpoint or os.environ.get(self.env_var) or output_dir() / "models" / self.default_name)
        ck = load_checkpoint(path)
        self.checkpoint = path
        self.device = torch.device(device) if device is not None else _default_device()
        self.net = build_network(self.kind)
        self.net.load_state_dict(ck["state_dict"])
        self.net.to(self.device).eval()
        self.kappa_scale, self.uncertain_kappa = 1.0, UNCERTAIN_KAPPA
        cal = path.with_name(path.stem + ".calibration.json")
        if calibrate and cal.is_file():
            c = json.loads(cal.read_text(encoding="utf-8"))
            self.kappa_scale = float(c.get("kappa_scale", 1.0))
            self.uncertain_kappa = float(c.get("uncertain_kappa", UNCERTAIN_KAPPA))

    @torch.no_grad()
    def raw(self, inputs: SessionInputs) -> tuple[np.ndarray, np.ndarray]:
        """The network's estimate and uncalibrated kappa for one session: two (T, 15) float64 arrays."""
        x = torch.from_numpy(pod_inputs(inputs.x_pod, inputs.x_phone, inputs.x_pod_phone)).to(self.device)
        out = self.net(x).cpu().double().numpy()                                # (15, 3, T); MPS has no float64
        theta = wrap_rad(np.arctan2(out[:, 1], out[:, 0])).T                    # (T, 15), wrapped to (-pi, pi]
        kappa = np.exp(out[:, 2]).T
        return np.ascontiguousarray(theta), np.ascontiguousarray(kappa)

    def predict(self, inputs: SessionInputs) -> Prediction:
        theta, kappa = self.raw(inputs)
        kappa = kappa * self.kappa_scale
        return Prediction(theta, kappa, kappa < self.uncertain_kappa)


class TCNP(PodModel):
    """TCN-P (:class:`PodTCN`) behind the contract; weights from ``MESQ_TCNP_WEIGHTS``."""


class TCNEVFP(PodModel):
    """TCN-EVF (:class:`TCNEVF`) behind the contract; weights from ``MESQ_TCNEVF_WEIGHTS``."""

    kind = "evf"
    env_var = "MESQ_TCNEVF_WEIGHTS"
    default_name = "evf_part1_seed0.pt"
