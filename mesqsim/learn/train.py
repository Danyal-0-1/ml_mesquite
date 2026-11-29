"""The training loop of TCN-P and TCN-EVF (docs/step_3/step3_simulation_explanation/LESSON_7_THE_TRAINING_LOOP.md).

``train(model, train_loader, val_loader, cfg)``: AdamW, the cos loss first, then the von Mises NLL, gradient clipping,
validation every ``val_every`` batches with patience, the best weights kept, restored and (if asked) saved outside
the repository. Every batch is a dict ``x`` (N, C, T), ``theta`` (N, T) rad, ``mask`` (N, T) bool.

For long runs (2026-11-28) the loop also has, all off by default so the kit's test is unchanged:
* a warm-up and cosine learning-rate schedule (``schedule="cosine"``, ``warmup_steps``, ``min_lr_ratio``);
* a wall-clock cap (``max_hours``);
* the switch to the NLL when the cos phase runs out of patience, instead of the end of training;
* the best weights of each phase saved, and the history written at every validation.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from ..conventions import wrap_rad
from ..paths import REPO_ROOT
from .loss import cos_loss, split_output, von_mises_nll

__all__ = ["DEFAULTS", "SELECT", "batch_loss", "evaluate", "scaled_nll", "save_checkpoint", "load_checkpoint",
           "lr_factor", "kept_check", "train"]

DEFAULTS = {"weight_decay": 1e-2, "grad_clip_norm": 1.0, "val_every": 200, "patience": 3, "device": "cpu",
            "save_to": None, "verbose": False, "schedule": None, "warmup_steps": 0, "min_lr_ratio": 0.02,
            "max_hours": None, "select": "nll", "amp": False}
"""The optional keys of ``cfg`` and their defaults (assumption; configs/twin.yaml, learning: comments)."""
SELECT = {"nll": "val_nll", "nll_scaled": "val_nll_scaled", "median": "val_median_deg"}
"""What the NLL phase keeps the best weights by: the raw validation NLL (the course), the NLL after the kappa scale
is fitted on validation (the long runs of 2026-11-29: the confidence is recalibrated that way before use), or the
validation median error."""


def kept_check(history: list[dict], select: str = "nll", phase: str | None = None) -> dict | None:
    """The history row whose weights the run kept for ``phase`` (default: its last phase), under the run's own rule
    (the cos loss in the cos phase, ``SELECT[select]`` in the NLL phase): the first check that reached the phase's
    final best score, as :func:`train` saves on a strict improvement. None if the phase has no check."""
    phase = phase or (history[-1]["phase"] if history else None)
    rows = [r for r in history if r["phase"] == phase]
    if not rows:
        return None
    key = "val_cos" if phase == "cos" else SELECT[select]
    return next((r for r in rows if r[key] == rows[-1]["best"]), None)


def _forward(model: nn.Module, x: Tensor, amp: bool) -> Tensor:
    """The network's output in float32; with ``amp``, its forward pass runs in bfloat16 autocast (CUDA, CPU)."""
    if not amp:
        return model(x)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
        return model(x).float()


def batch_loss(model: nn.Module, batch: dict[str, Tensor], device: torch.device, nll: bool,
               amp: bool = False) -> tuple[Tensor, int]:
    """One batch's masked loss (the NLL if ``nll``, else the cos loss) and its number of scored cells."""
    x, theta, mask = (batch[k].to(device, non_blocking=True) for k in ("x", "theta", "mask"))
    cos_sin, log_kappa = split_output(_forward(model, x, amp))
    loss = von_mises_nll(cos_sin, log_kappa, theta, mask) if nll else cos_loss(cos_sin, theta, mask)
    return loss, int(mask.sum())


@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable[dict[str, Tensor]], device: torch.device,
             amp: bool = False) -> dict[str, float]:
    """The cos loss and the NLL, weighted by scored cells, and the median error in degrees, in eval mode."""
    was_training = model.training
    model.eval()
    sums, cells, errors, kappas = {"cos": 0.0, "nll": 0.0}, 0, [], []
    for batch in loader:
        x, theta, mask = (batch[k].to(device, non_blocking=True) for k in ("x", "theta", "mask"))
        cos_sin, log_kappa = split_output(_forward(model, x, amp))
        n = int(mask.sum())
        sums["cos"] += float(cos_loss(cos_sin, theta, mask)) * n
        sums["nll"] += float(von_mises_nll(cos_sin, log_kappa, theta, mask)) * n
        cells += n
        theta_hat = torch.atan2(cos_sin[..., 1], cos_sin[..., 0])
        errors.append((theta_hat - theta)[mask].cpu().double().numpy())   # MPS has no float64: CPU first
        kappas.append(log_kappa.squeeze(-1)[mask].cpu().double().exp().numpy())
    model.train(was_training)
    if not errors:
        return {"val_cos": math.nan, "val_nll": math.nan, "val_median_deg": math.nan, "val_cells": 0,
                "val_kappa_scale": math.nan, "val_nll_scaled": math.nan}
    err_rad = np.abs(wrap_rad(np.concatenate(errors)))
    scale, nll_scaled = scaled_nll(err_rad, np.concatenate(kappas))
    return {"val_cos": sums["cos"] / max(cells, 1), "val_nll": sums["nll"] / max(cells, 1),
            "val_median_deg": float(np.median(np.rad2deg(err_rad))), "val_cells": cells,
            "val_kappa_scale": scale, "val_nll_scaled": nll_scaled}


def scaled_nll(err_rad: np.ndarray, kappa: np.ndarray, max_cells: int = 400_000) -> tuple[float, float]:
    """The von Mises NLL of the errors at the best single kappa scale a (kappa' = a * kappa, the direction fixed),
    and a: the model's NLL once its confidence is recalibrated on validation (temperature scaling), as it will be
    used. A fixed subsample of the cells keeps it fast; it is the same subsample at every check."""
    from scipy.optimize import minimize_scalar
    from scipy.special import i0e

    idx = np.random.default_rng(0).choice(err_rad.size, max_cells, replace=False) if err_rad.size > max_cells else \
        np.arange(err_rad.size)
    omc, k = 1.0 - np.cos(err_rad[idx]), np.maximum(kappa[idx], 1e-12)

    def nll(log_a: float) -> float:
        ka = np.exp(log_a) * k
        return float(np.mean(ka * omc + math.log(2 * math.pi) + np.log(i0e(ka))))

    res = minimize_scalar(nll, bounds=(-10.0, 5.0), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(res.x)), float(res.fun)


def save_checkpoint(path: str | Path, state: dict[str, Tensor], cfg: dict, history: list[dict]) -> Path:
    """Save the weights, the settings and the history to ``path``, which must lie outside the repository (rule 3)."""
    path = Path(path).resolve()
    if path.is_relative_to(REPO_ROOT):
        raise ValueError(f"save_checkpoint: {path} is inside the repository; weights go under $MESQ_OUTPUT_DIR/models")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "cfg": cfg, "history": history}, path)
    return path


def load_checkpoint(path: str | Path) -> dict:
    """A checkpoint of :func:`save_checkpoint`, loaded with ``weights_only=True``: tensors and plain values only, plus
    torch's version string, which early checkpoints of 2026-11-28 store in their settings."""
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)


def lr_factor(step: int, total: int | None, warmup: int, min_ratio: float) -> float:
    """The learning rate's multiplier at ``step``: a linear warm-up, then a cosine decay to ``min_ratio`` at ``total``
    (Loshchilov & Hutter 2017); constant after the warm-up when ``total`` is unknown."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    if not total or total <= warmup:
        return 1.0
    p = min(1.0, (step - warmup) / (total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


def train(model: nn.Module, train_loader: Iterable[dict[str, Tensor]], val_loader: Iterable[dict[str, Tensor]],
          cfg: dict) -> list[dict]:
    """Train ``model`` in place; return the history, one dict per validation. The best weights of the last phase are
    restored at the end. ``cfg`` needs ``epochs``, ``lr`` and ``seed``; ``cos_epochs`` defaults to all epochs."""
    torch.manual_seed(cfg["seed"])
    c = DEFAULTS | cfg
    device = torch.device(c["device"])
    epochs = c["epochs"]
    cos_epochs = c.get("cos_epochs", epochs)
    has_nll = cos_epochs < epochs
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    try:
        total = len(train_loader) * epochs  # type: ignore[arg-type]
    except TypeError:
        total = None
    sched = None
    if c["schedule"] == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, c["warmup_steps"],
                                                                           c["min_lr_ratio"]))
    elif c["schedule"] is not None:
        raise ValueError(f"train: schedule must be None or 'cosine', got {c['schedule']!r}")
    save = Path(c["save_to"]) if c["save_to"] else None
    history: list[dict] = []
    best_state, best, bad, step, running, t0 = None, math.inf, 0, 0, [], time.perf_counter()

    def check(epoch: int, nll: bool) -> str | None:
        """Validate, keep and save the best weights of this phase; say "patience" or "time" when it is time to stop."""
        nonlocal best_state, best, bad, running
        row = {"step": step, "epoch": epoch, "phase": "nll" if nll else "cos",
               "train_loss": float(np.mean(running)) if running else math.nan, "lr": opt.param_groups[0]["lr"],
               "seconds": time.perf_counter() - t0} | evaluate(model, val_loader, device, c["amp"])
        running = []
        score = row[SELECT[c["select"]]] if nll else row["val_cos"]
        if score < best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if save is not None:  # the cos phase's best gets its own file when an NLL phase follows
                path = save.with_name(save.stem + "_cos" + save.suffix) if (has_nll and not nll) else save
                save_checkpoint(path, best_state, cfg, history + [row])
        else:
            bad += 1
        history.append(row | {"best": best})
        if save is not None:
            save.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(save.with_name(save.stem + "_last" + save.suffix),
                            {k: v.detach().clone() for k, v in model.state_dict().items()}, cfg, history)
            save.with_name(save.stem + ".history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if c["verbose"]:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in history[-1].items()),
                  flush=True)
        if bad >= c["patience"]:
            return "patience"
        if c["max_hours"] and time.perf_counter() - t0 > 3600.0 * c["max_hours"]:
            return "time"
        return None

    if c["select"] not in SELECT:
        raise ValueError(f"train: select must be one of {sorted(SELECT)}, got {c['select']!r}")
    stop, forced_nll, in_nll, epoch, nll = False, False, False, 0, False
    for epoch in range(epochs):
        nll = forced_nll or epoch >= cos_epochs
        if nll and not in_nll:  # the switch: judge the last cos steps, then start the NLL from the best direction
            in_nll = True
            if running:
                check(max(epoch - 1, 0), False)
            if best_state is not None:
                model.load_state_dict(best_state)
            best, bad = math.inf, 0  # the loss has changed: comparisons start again
        for batch in train_loader:
            loss, _ = batch_loss(model, batch, device, nll, c["amp"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"train: loss {loss.item()} at step {step}, epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip_norm"])
            opt.step()
            if sched is not None:
                sched.step()
            step += 1
            running.append(loss.item())
            if step % c["val_every"] == 0:
                why = check(epoch, nll)
                if why == "patience" and not nll and has_nll:
                    forced_nll = True  # the direction has stopped improving: on to the NLL
                    break
                if why:
                    stop = True
                    break
        if stop:
            break
    if running or not history:
        check(epoch, nll)
    if best_state is not None:
        model.load_state_dict(best_state)
    return history
