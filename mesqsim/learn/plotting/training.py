"""Training curves from a run's history (``<run>.history.json``, one row per validation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ... import plotstyle
from ...plotstyle import INK_2, MUTED, SERIES, plt
from ..train import kept_check


def _switch(rows: list[dict]) -> int | None:
    return next((r["step"] for r in rows if r["phase"] == "nll"), None)


def training_curves(history: list[dict], title: str, path: Path, select: str = "nll") -> Path:
    """Four panels against the step: the training loss, the validation cos loss, the validation NLL and the
    validation median error; the switch from the cos loss to the NLL is marked, the learning rate shaded, and the
    kept check under the run's own selection rule ``select`` (mesqsim.learn.train.SELECT) drawn in green."""
    plotstyle.apply()
    step = np.array([r["step"] for r in history])
    phase = np.array([r["phase"] for r in history])
    sw = _switch(history)
    kept = kept_check(history, select)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    panels = [("train_loss", "training loss (cos, then NLL)"), ("val_cos", "validation cos loss"),
              ("val_nll", "validation NLL"), ("val_median_deg", "validation median error (deg)")]
    for ax, (key, label) in zip(axes.flat, panels, strict=True):
        y = np.array([r[key] for r in history], dtype=float)
        for ph, col in (("cos", SERIES[0]), ("nll", SERIES[1])):
            m = phase == ph
            if m.any():
                ax.plot(step[m], y[m], "o-", ms=2.5, color=col, label=f"{ph} phase")
        if key == "val_nll":
            ax.axhline(np.log(2 * np.pi), color=MUTED, ls=":", lw=1, label="log 2π (knows nothing)")
            finite = y[np.isfinite(y)]
            if finite.size and np.nanmax(finite) > 20:
                ax.set_yscale("log")
        if sw is not None:
            ax.axvline(sw, color=INK_2, ls="--", lw=0.8)
        ax.set_title(label)
        if key.startswith("val") and kept is not None:
            ax.axvline(kept["step"], color=SERIES[2], lw=0.8, alpha=0.6)
    ax_lr = axes[0, 0].twinx()
    ax_lr.plot(step, [r.get("lr", np.nan) for r in history], color=MUTED, lw=0.8)
    ax_lr.set_ylabel("learning rate", color=MUTED)
    ax_lr.grid(False)
    axes[0, 0].legend(loc="upper right")
    axes[1, 0].legend(loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("training step (batches of 32 windows)")
    fig.suptitle(f"{title}: dashed = switch to the NLL, green = the kept (best) check", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def validation_comparison(histories: dict[str, list[dict]], path: Path) -> Path:
    """Validation median error and validation NLL of several runs against the training step."""
    plotstyle.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (name, h), col in zip(histories.items(), SERIES, strict=False):
        step = [r["step"] for r in h]
        a.plot(step, [r["val_median_deg"] for r in h], "-", color=col, label=name)
        nll = [r["val_nll"] if r["phase"] == "nll" else np.nan for r in h]
        b.plot(step, nll, "-", color=col, label=name)
    a.set_title("validation median error (deg)")
    b.set_title("validation NLL (NLL phase)")
    b.axhline(np.log(2 * np.pi), color=MUTED, ls=":", lw=1, label="log 2π")
    for ax in (a, b):
        ax.set_xlabel("training step")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
