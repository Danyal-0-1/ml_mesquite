"""Evaluating trained per-pod models beyond the scorer's tables (docs/step_3/results/).

The scorer (:mod:`mesqsim.learn.scorer`) is the official measure. This module adds what the paper's protocol needs
and the scorer does not keep:

* predictions cached once per session (``<dir>/<session id>.npz``: the estimate and the *uncalibrated* kappa), so
  one inference serves every table and figure;
* a kappa scale fitted on the validation split by maximum likelihood, the only thing fitted after training
  (temperature scaling, Guo et al. 2017), then applied unchanged to the test split;
* per-subject sums of the error, for the paired contrasts over subjects of
  :func:`mesqsim.results_step3.contrasts` (the same bootstrap and Holm correction as the baselines);
* the joint-level errors derived from per-pod estimates, by joint type, for H3;
* the error per pod, per stratum, the coverage, the reliability and the selective risk.

Truth is read here, as in the scorer, never by a model (CLAUDE.md rule 8). The masks are the scorer's: valid ε
outside the ``transition`` blends; valid δ outside them for the derived joints.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..body import JOINTS, PODS
from ..conventions import vm_halfwidth_rad, wrap_rad
from .scorer import BOOT_EDGES_MIN, SELECTIVE, iterate_split, reliability
from .store import MOTION_CODES, SLIP_BITS

__all__ = ["STRATA", "SplitErrors", "cache_predictions", "load_split", "fit_kappa_scale", "pooled", "per_unit",
           "per_stratum", "coverage", "selective", "subject_sums", "summary_row", "reliability_table"]

STRATA = ("since_boot_min", "motion", "slip", "suit", "hipsalt")
JTYPE = np.array([j.jtype for j in JOINTS])


@dataclass
class SplitErrors:
    """Every valid cell of one split for one model: ε errors and kappa per pod, derived δ errors per joint."""

    err_deg: np.ndarray                       # (M,) |wrap(ε̂ - ε)| in degrees
    kappa: np.ndarray                         # (M,) uncalibrated kappa
    pod: np.ndarray                           # (M,) pod index
    subject: np.ndarray                       # (M,) index into ``subjects``
    strata: dict[str, np.ndarray]             # name -> (M,) index into ``labels[name]``
    d_err_deg: np.ndarray                     # (D,) |wrap(δ̂ - δ)| in degrees, δ̂_pc = ε̂_c - ε̂_p
    d_joint: np.ndarray                       # (D,) joint index
    d_subject: np.ndarray                     # (D,) index into ``subjects``
    subjects: list[str]
    labels: dict[str, list[str]]
    steps: int = 0
    sessions: int = 0
    predict_seconds: float = 0.0
    meta: dict = field(default_factory=dict)


def cache_predictions(model, root: Path, split: str, out_dir: Path, max_sessions: int | None = None) -> float:
    """Run ``model.raw`` once on every session of ``split`` that is not cached yet; return the seconds spent."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    for row, inputs, _y, _st in iterate_split(root, split, max_sessions):
        path = out_dir / f"{row.id}.npz"
        if path.is_file():
            continue
        t0 = time.perf_counter()
        theta, kappa = model.raw(inputs)
        dt = time.perf_counter() - t0
        spent += dt
        np.savez(path, theta=theta.astype(np.float32), kappa=kappa.astype(np.float32), seconds=dt,
                 steps=inputs.steps)
    return spent


def _codes(values: np.ndarray, labels: dict[str, int]) -> np.ndarray:
    out = np.empty(values.shape, dtype=np.int8)
    for v in np.unique(values):
        out[values == v] = labels.setdefault(str(v), len(labels))
    if len(labels) > 127:
        raise ValueError(f"_codes: {len(labels)} labels do not fit in int8")
    return out


def load_split(root: Path, split: str, pred_dir: Path, max_sessions: int | None = None) -> SplitErrors:
    """The cached predictions of one model on ``split``, joined with the truth and the strata."""
    motion_name = {v: n for n, v in MOTION_CODES.items()}
    subj_idx: dict[str, int] = {}
    lab: dict[str, dict[str, int]] = {s: {} for s in STRATA}
    parts: dict[str, list] = {k: [] for k in ("err", "kappa", "pod", "subject", "d_err", "d_joint", "d_subject")}
    strata_parts: dict[str, list] = {s: [] for s in STRATA}
    steps = sessions = 0
    seconds = 0.0
    for row, inputs, y, st in iterate_split(root, split, max_sessions):
        with np.load(pred_dir / f"{row.id}.npz") as f:
            theta, kappa = f["theta"].astype(np.float64), f["kappa"].astype(np.float64)
            seconds += float(f["seconds"])
        trans = st["transition"][:, None]
        valid = y["valid_eps"] & ~trans
        err = np.rad2deg(np.abs(wrap_rad(theta - y["y_eps"])))
        t_idx, p_idx = np.nonzero(valid)
        s = subj_idx.setdefault(inputs.attrs["subject"], len(subj_idx))
        parts["err"].append(err[t_idx, p_idx].astype(np.float32))
        parts["kappa"].append(kappa[t_idx, p_idx].astype(np.float32))
        parts["pod"].append(p_idx.astype(np.int8))
        parts["subject"].append(np.full(t_idx.size, s, np.int16))
        cond = json.loads(inputs.attrs.get("conditions", "{}"))
        boot = np.searchsorted(BOOT_EDGES_MIN, st["time_since_boot_s"] / 60.0, side="right") - 1
        per_step = {"since_boot_min": np.array([f"{BOOT_EDGES_MIN[i]:g}-{BOOT_EDGES_MIN[i + 1]:g}" for i in boot]),
                    "motion": np.array([motion_name.get(int(m), "other") for m in st["motion"]]),
                    "slip": np.array(["+".join(n for n, b in SLIP_BITS.items() if v & b) or "none"
                                      for v in st["slip"]]),
                    "suit": np.full(inputs.steps, inputs.attrs.get("suit_version", "")),
                    "hipsalt": np.full(inputs.steps, str(cond.get("hipsalt", True)))}
        for name in STRATA:
            strata_parts[name].append(_codes(per_step[name], lab[name])[t_idx])
        d_hat = np.stack([wrap_rad(theta[:, j.child] - theta[:, j.parent]) for j in JOINTS], axis=1)
        d_err = np.rad2deg(np.abs(wrap_rad(d_hat - y["y_delta"])))
        dt_idx, dj_idx = np.nonzero(y["valid_delta"] & ~trans)
        parts["d_err"].append(d_err[dt_idx, dj_idx].astype(np.float32))
        parts["d_joint"].append(dj_idx.astype(np.int8))
        parts["d_subject"].append(np.full(dt_idx.size, s, np.int16))
        steps += inputs.steps
        sessions += 1
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    labels = {name: [k for k, _ in sorted(d.items(), key=lambda kv: kv[1])] for name, d in lab.items()}
    subjects = [k for k, _ in sorted(subj_idx.items(), key=lambda kv: kv[1])]
    return SplitErrors(cat["err"], cat["kappa"], cat["pod"], cat["subject"],
                       {n: np.concatenate(v) for n, v in strata_parts.items()}, cat["d_err"], cat["d_joint"],
                       cat["d_subject"], subjects, labels, steps, sessions, seconds)


def fit_kappa_scale(err_deg: np.ndarray, kappa: np.ndarray, max_cells: int = 4_000_000, seed: int = 0) -> float:
    """The scale a > 0 that maximises the von Mises likelihood of the errors under kappa' = a * kappa (the direction
    fixed): NLL(a) = a*kappa*(1 - cos d) + log 2pi + log i0e(a*kappa), averaged over the cells. Convex in a."""
    from scipy.optimize import minimize_scalar
    from scipy.special import i0e

    rng = np.random.default_rng(seed)
    pick = rng.choice(err_deg.size, min(max_cells, err_deg.size), replace=False) if err_deg.size > max_cells else \
        np.arange(err_deg.size)
    omc = 1.0 - np.cos(np.deg2rad(err_deg[pick].astype(np.float64)))
    k = kappa[pick].astype(np.float64)

    def nll(log_a: float) -> float:
        ka = np.exp(log_a) * k
        return float(np.mean(ka * omc + np.log(2 * np.pi) + np.log(i0e(ka))))

    res = minimize_scalar(nll, bounds=(-8.0, 4.0), method="bounded", options={"xatol": 1e-5})
    return float(np.exp(res.x))


def pooled(err: np.ndarray) -> dict:
    """n, mean, median and P95 of a set of errors in degrees."""
    if err.size == 0:
        return {"n": 0, "mean_deg": np.nan, "median_deg": np.nan, "p95_deg": np.nan}
    e = err.astype(np.float64)
    return {"n": int(e.size), "mean_deg": float(e.mean()), "median_deg": float(np.median(e)),
            "p95_deg": float(np.percentile(e, 95))}


def per_unit(err: np.ndarray, unit: np.ndarray, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"unit": n} | pooled(err[unit == i]) for i, n in enumerate(names)])


def per_stratum(err: np.ndarray, codes: np.ndarray, labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"value": lab} | pooled(err[codes == i]) for i, lab in enumerate(labels)])


def coverage(err_deg: np.ndarray, kappa: np.ndarray, level: float) -> float:
    """The share of errors inside the central von Mises interval of probability ``level``."""
    return float(np.mean(err_deg <= np.rad2deg(vm_halfwidth_rad(kappa.astype(np.float64), level))))


def selective(err_deg: np.ndarray, kappa: np.ndarray, fractions=SELECTIVE) -> dict[str, float]:
    """The median error of the most confident ``f`` of the cells, for each fraction (the scorer's selective risk)."""
    order = np.argsort(-kappa, kind="mergesort")
    return {f"{int(100 * f)}%": float(np.median(err_deg[order[: max(1, int(f * err_deg.size))]])) for f in fractions}


def subject_sums(err: np.ndarray, subject: np.ndarray, subjects: list[str]) -> dict[str, list]:
    """Per subject: [sum of the errors, number of cells] (the structure of the baselines' paired contrasts)."""
    sums = np.bincount(subject, weights=err.astype(np.float64), minlength=len(subjects))
    ns = np.bincount(subject, minlength=len(subjects))
    return {s: [float(sums[i]), int(ns[i])] for i, s in enumerate(subjects) if ns[i]}


def summary_row(name: str, e: SplitErrors, kappa_scale: float = 1.0) -> dict:
    """One model's headline numbers on one split: ε pooled, derived δ pooled and by joint type, coverage."""
    k = e.kappa.astype(np.float64) * kappa_scale
    row = {"model": name} | {f"eps_{k_}": v for k_, v in pooled(e.err_deg).items()}
    row |= {f"delta_{k_}": v for k_, v in pooled(e.d_err_deg).items()}
    for t in ("hinge", "2dof", "3dof"):
        sel = np.isin(e.d_joint, np.flatnonzero(JTYPE == t))
        row[f"delta_{t}_median_deg"] = pooled(e.d_err_deg[sel])["median_deg"]
    row["eps_HipsAlt_median_deg"] = pooled(e.err_deg[e.pod == [p.name for p in PODS].index("HipsAlt")])["median_deg"]
    row["cov68"], row["cov95"] = coverage(e.err_deg, k, 0.68), coverage(e.err_deg, k, 0.95)
    row["kappa_scale"] = kappa_scale
    row |= {f"selective_{f}": v for f, v in selective(e.err_deg, k).items()}
    row["ms_per_session_step"] = 1e3 * e.predict_seconds / max(e.steps, 1)
    return row


def reliability_table(e: SplitErrors, kappa_scale: float = 1.0) -> pd.DataFrame:
    """The scorer's reliability table, for the given kappa scale."""
    return reliability(e.err_deg.astype(np.float64), e.kappa.astype(np.float64) * kappa_scale)
