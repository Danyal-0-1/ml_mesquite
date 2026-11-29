"""Does the confidence mean what it says? Reliability, selective risk, and kappa against the error."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ... import plotstyle
from ...plotstyle import INK_2, MUTED, SERIES, plt


def reliability_diagram(tables: dict[str, pd.DataFrame], path: Path, title: str) -> Path:
    """Empirical against nominal coverage of the central von Mises interval; the diagonal is calibration."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":", label="calibrated")
    styles = ["-", "--"]
    for i, (name, t) in enumerate(tables.items()):
        ax.plot(t["nominal"], t["empirical"], styles[i % 2], marker="o", ms=3, color=SERIES[(i // 2) % len(SERIES)],
                label=name)
    ax.set_xlabel("nominal coverage of the interval")
    ax.set_ylabel("share of errors inside it")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def selective_risk(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> Path:
    """Median error of the most confident fraction of steps, against the fraction kept."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for (name, (frac, med)), col in zip(curves.items(), SERIES, strict=False):
        ax.plot(100 * frac, med, color=col, label=name)
    ax.set_xlabel("steps kept, the most confident first (%)")
    ax.set_ylabel("median |error| of the kept steps (deg)")
    ax.invert_xaxis()
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def kappa_vs_error(binned: dict[str, pd.DataFrame], path: Path, title: str) -> Path:
    """Median error per decile of kappa, with the error a calibrated kappa implies (its 50 % half-width)."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for (name, t), col in zip(binned.items(), SERIES, strict=False):
        ax.plot(t["kappa_median"], t["err_median_deg"], "o-", ms=3, color=col, label=f"{name}: observed")
        ax.plot(t["kappa_median"], t["implied_median_deg"], ":", color=col, label=f"{name}: implied by κ")
    ax.set_xscale("log")
    ax.set_xlabel("κ̂ (calibrated), median of its decile")
    ax.set_ylabel("median |error| (deg)")
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.axhline(90, color=INK_2, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
