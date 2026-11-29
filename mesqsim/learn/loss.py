"""The losses of TCN-P and TCN-EVF (docs/step_3/step3_simulation_explanation/LESSON_6_THE_LOSSES.md).

Shapes follow the kit: ``cos_sin`` (N, T, 2) raw, ``log_kappa`` (N, T, 1), ``theta`` (N, T) in radians, ``mask``
(N, T) bool. Each loss is the mean over the True entries of ``mask``; masked-out cells never enter the arithmetic.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["EPS", "LOG_2PI", "split_output", "one_minus_cos", "cos_loss", "von_mises_nll"]

EPS = 1e-8
"""The smallest norm of (c, s) that ``F.normalize`` divides by (assumption): below it the output has no direction."""
LOG_2PI = math.log(2.0 * math.pi)


def split_output(out: Tensor) -> tuple[Tensor, Tensor]:
    """The network's (N, 3, T) -> ``cos_sin`` (N, T, 2) and ``log_kappa`` (N, T, 1), as views."""
    return out[:, :2].transpose(1, 2), out[:, 2:3].transpose(1, 2)


def one_minus_cos(cos_sin: Tensor, theta: Tensor) -> Tensor:
    """1 - cos(theta - theta_hat) for ``cos_sin`` (..., 2) and ``theta`` (...), as half the squared chord between the
    unit vectors: exact in float32 even for small errors."""
    u = F.normalize(cos_sin, dim=-1, eps=EPS)
    t = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    return 0.5 * (u - t).square().sum(-1)


def cos_loss(cos_sin: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
    """Mean of 1 - cos(theta - theta_hat) over the mask: 0 when right, 2 when opposite."""
    return one_minus_cos(cos_sin[mask], theta[mask]).sum() / mask.sum().clamp(min=1)


def von_mises_nll(cos_sin: Tensor, log_kappa: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
    """Mean von Mises negative log-likelihood over the mask, kappa = exp(log_kappa), never clamped here:
    -kappa cos d + log 2 pi + log I0(kappa) = kappa (1 - cos d) + log 2 pi + log i0e(kappa), with no overflow."""
    kappa = log_kappa[mask].squeeze(-1).exp()                                       # (M,)
    nll = kappa * one_minus_cos(cos_sin[mask], theta[mask]) + LOG_2PI + torch.log(torch.special.i0e(kappa))
    return nll.sum() / mask.sum().clamp(min=1)
