"""Comparisons of the learned models with the baselines on one split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ... import plotstyle
from ...plotstyle import INK_2, MUTED, SERIES, plt


def error_cdf(errors: dict[str, np.ndarray], refs: dict[str, float], path: Path, title: str) -> Path:
    """The cumulative distribution of |error| for each model; reference medians drawn as vertical lines."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    grid = np.linspace(0, 180, 721)
    for (name, e), col in zip(errors.items(), SERIES, strict=False):
        srt = np.sort(e.astype(np.float64))
        ax.plot(grid, np.searchsorted(srt, grid, side="right") / max(srt.size, 1), color=col, label=name)
    for i, (name, med) in enumerate(refs.items()):
        ax.axvline(med, color=MUTED, ls=(0, (2, 2 + i)), lw=1)
        ax.text(med + 1, 0.04 + 0.07 * i, f"{name} median", color=INK_2, fontsize=7)
    ax.axhline(0.5, color=MUTED, lw=0.6)
    ax.set_xlabel("|error| (deg)")
    ax.set_ylabel("share of valid steps")
    ax.set_xlim(0, 180)
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _grouped_bars(ax, table: pd.DataFrame, methods: list[str], labels: list[str]) -> None:
    width = 0.8 / len(methods)
    x = np.arange(len(labels))
    for i, (m, col) in enumerate(zip(methods, SERIES, strict=False)):
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, table[m].to_numpy(dtype=float), width, color=col, label=m)
    ax.set_xticks(x, labels, rotation=40, ha="right")


def per_pod(table: pd.DataFrame, methods: list[str], path: Path, title: str) -> Path:
    """Median ε error per pod (rows: pods; columns: methods)."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    _grouped_bars(ax, table, methods, list(table.index))
    ax.set_ylabel("median |error| (deg)")
    ax.set_title(title)
    ax.legend(ncol=len(methods))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def joint_types(table: pd.DataFrame, methods: list[str], path: Path, title: str) -> Path:
    """Median δ error per joint type (rows: hinge, 2-DoF, 3-DoF, all; columns: methods)."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _grouped_bars(ax, table, methods, list(table.index))
    ax.set_ylabel("median |error| (deg)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def strata_panels(tables: dict[str, pd.DataFrame], methods: list[str], path: Path, title: str) -> Path:
    """One panel per stratum (rows: the stratum's values; columns: methods), median ε error."""
    plotstyle.apply()
    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items(), strict=True):
        _grouped_bars(ax, t, methods, list(t.index))
        ax.set_title(name)
        ax.set_ylabel("median |error| (deg)")
    axes[0, 0].legend()
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def contrasts_forest(con: pd.DataFrame, path: Path, title: str) -> Path:
    """Paired contrasts (a - b of the per-subject mean error) with their 95 % bootstrap intervals."""
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(con) + 1.2))
    y = np.arange(len(con))[::-1]
    ax.errorbar(con["mean"], y, xerr=[con["mean"] - con["lo"], con["hi"] - con["mean"]], fmt="o", color=SERIES[0],
                ecolor=SERIES[0], capsize=3)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_yticks(y, [f"{r.target}: {r.a} − {r.b}" for r in con.itertuples()])
    ax.set_xlabel("difference of the per-subject mean |error| (deg); left of 0 = a is better")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
