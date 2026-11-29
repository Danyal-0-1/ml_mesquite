"""The learned models' results: tables, figures and docs/step_3/results/RESULTS_MODELS.md from one command.

    python scripts/make_results_models.py                    # both models, validation then test (about an hour)
    python scripts/make_results_models.py --max-sessions 2   # a quick check of the pipeline

For each trained per-pod model (``$MESQ_OUTPUT_DIR/models/<name>.pt``):
1. predictions are cached once per session of the validation and the test split
   (``$MESQ_OUTPUT_DIR/predictions/<checkpoint stem>``, so ``--ckpt-suffix`` never reuses another checkpoint's);
2. one kappa scale is fitted on the **validation** split (temperature scaling) and saved next to the checkpoint
   (``<checkpoint stem>.calibration.json``), where the scoring wrapper reads it; nothing is fitted on the test split;
3. the paper's tables are computed on both splits (Section 10 of final_paper): ε per pod, the derived δ per joint
   type (H3), coverage and reliability (H5), per pod far and near the pelvis (H7), the strata, selective risk;
4. the baselines come from ``make_results_step3.py`` (``results_step3/<dataset>/baselines_<split>.csv`` and, for
   the paired contrasts over subjects, ``subjects_<split>.csv``);
5. the turned-pod test of the model kit is measured for each model;
6. the figures go to ``docs/step_3/results/figures``, the tables to ``docs/step_3/results/tables``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mesqsim import results_step3 as r3  # noqa: E402
from mesqsim.body import JOINTS, PODS  # noqa: E402
from mesqsim.conventions import vm_halfwidth_rad, wrap_rad  # noqa: E402
from mesqsim.learn import evaluation as ev  # noqa: E402
from mesqsim.learn import plotting  # noqa: E402
from mesqsim.learn.models import TCNEVFP, TCNP  # noqa: E402
from mesqsim.learn.train import kept_check, load_checkpoint  # noqa: E402
from mesqsim.paths import output_dir  # noqa: E402
from mesqsim.twin.config import load_twin_config  # noqa: E402

MODELS = {"tcnp": ("TCN-P", TCNP), "evf": ("TCN-EVF", TCNEVFP)}
POD_NAMES = [p.name for p in PODS]
DISTAL = ("LeftForeArm", "LeftHand", "RightForeArm", "RightHand", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot")
TYPE_NAME = {"hinge": "hinge", "2dof": "2-DoF", "3dof": "3-DoF"}
EPS_BASELINES = ("B0", "RIGID+B1", "RIGID+GEO")
DELTA_BASELINES = ("B0", "GEO-ID")


def banner() -> str:
    cfgt = load_twin_config()
    labels = Counter(leaf.get("label") for _, leaf in cfgt.leaves())
    parts = ", ".join(f"{labels.get(k, 0)} {k}" for k in ("fitted", "measured", "datasheet", "firmware",
                                                          "assumption"))  # fmt: skip
    return (f"> **Twin `{cfgt.hash()[:12]}`, AMASS motion.** Twin parameters: {parts}. Every number below is a twin "
            "number: the learned models are trained, selected and tested on simulated sessions of real human motion.")


def f2(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.2f}"


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


COMMITTED = ROOT / "docs" / "step_3" / "results" / "baselines"
"""Copies of make_results_step3.py's summary tables (2026-11-29), for machines without AMASS to recompute them."""


def baseline_file(name: str, dataset: str) -> Path:
    p = output_dir() / "results_step3" / dataset / name
    return p if p.is_file() else COMMITTED / name


def baselines(split: str, dataset: str) -> pd.DataFrame | None:
    p = baseline_file(f"baselines_{split}.csv", dataset)
    return pd.read_csv(p) if p.is_file() else None


def base_value(b: pd.DataFrame | None, target: str, method: str, unit: str = "all", stratum: str = "all",
               value: str = "all", col: str = "median_deg") -> float:
    if b is None:
        return float("nan")
    m = b[(b["target"] == target) & (b["method"] == method) & (b["stratum"] == stratum) & (b["value"] == value)
          & (b["unit"] == unit)]  # fmt: skip
    return float(m[col].iloc[0]) if len(m) else float("nan")


def turned_pod(model_cls, checkpoint: Path, device=None) -> dict[str, float]:
    """The kit's turned-pod test, measured: the median over the session's last half of wrap(ε̂' - ε̂ + γ) for pod 10
    (the left shin) turned alone by γ; the kit asks for |·| < 2°. Needs AMASS and the SMPL+H model."""
    spec = importlib.util.spec_from_file_location("kit", ROOT / "tests" / "test_model_kit.py")
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    from mesqsim.twin import session_checks as sc

    if not sc.available():
        return {}
    model = model_cls(checkpoint=checkpoint, device=device, calibrate=False)
    base = np.asarray(model.predict(kit._turned_features()).theta_rad)
    half = slice(base.shape[0] // 2, None)
    out = {}
    for g_deg in (30.0, 90.0, 180.0):
        g = np.deg2rad(g_deg)
        th = np.asarray(model.predict(kit._turned_features(pod=10, gamma=g)).theta_rad)
        out[f"{g_deg:g}"] = float(np.rad2deg(np.median(wrap_rad(th[half, 10] - base[half, 10] + g))))
        others = [p for p in range(15) if p != 10]
        out[f"{g_deg:g}_others_max"] = float(np.rad2deg(np.max(np.abs(np.median(
            wrap_rad(th[half][:, others] - base[half][:, others]), axis=0)))))
    return out


def kappa_deciles(e: ev.SplitErrors, scale: float) -> pd.DataFrame:
    k = e.kappa.astype(np.float64) * scale
    edges = np.quantile(k, np.linspace(0, 1, 11))
    rows = []
    for i in range(10):
        m = (k >= edges[i]) & (k <= edges[i + 1]) if i == 9 else (k >= edges[i]) & (k < edges[i + 1])
        if not m.any():
            continue
        km = float(np.median(k[m]))
        rows.append({"decile": i + 1, "kappa_median": km, "err_median_deg": float(np.median(e.err_deg[m])),
                     "implied_median_deg": float(np.rad2deg(vm_halfwidth_rad(np.array([km]), 0.5))[0]),
                     "n": int(m.sum())})
    return pd.DataFrame(rows)


def selective_curve(e: ev.SplitErrors, scale: float) -> tuple[np.ndarray, np.ndarray]:
    k = e.kappa.astype(np.float64) * scale
    order = np.argsort(-k, kind="mergesort")
    srt = e.err_deg[order]
    frac = np.linspace(0.05, 1.0, 20)
    return frac, np.array([float(np.median(srt[: max(1, int(f * srt.size))])) for f in frac])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--dataset", default="twin_v1")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-sessions", type=int)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--boot-seed", type=int, default=20261121)
    ap.add_argument("--out", default=str(ROOT / "docs" / "step_3" / "results"))
    ap.add_argument("--no-turned-pod", action="store_true")
    ap.add_argument("--ckpt-suffix", default="", help="e.g. _cos: the best checkpoint of the cos phase")
    args = ap.parse_args()
    t0 = time.perf_counter()
    root = output_dir() / "datasets" / args.dataset
    out = Path(args.out)
    figs, tabs = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    quick = args.max_sessions is not None
    tag = "_quick" if quick else ""

    errs: dict[tuple[str, str], ev.SplitErrors] = {}
    scales, histories, turned, infos = {}, {}, {}, {}
    for kind in args.models:
        label, cls = MODELS[kind]
        name = f"{kind}_part{args.part}_seed{args.seed}"
        ckpt = output_dir() / "models" / f"{name}{args.ckpt_suffix}.pt"
        model = cls(checkpoint=ckpt, device=args.device, calibrate=False)
        hist_path = ckpt.with_name(f"{name}.history.json")
        histories[label] = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else []
        keys = ("epochs", "cos_epochs", "lr", "schedule", "warmup_steps", "patience", "val_every", "train_windows",
                "train_sessions", "select")
        cfg = load_checkpoint(ckpt)["cfg"]
        infos[label] = {"checkpoint": ckpt.name, "cfg": {k: v for k, v in cfg.items() if k in keys}}
        for split in ("val", "test"):
            pdir = output_dir() / "predictions" / f"{ckpt.stem}{tag}" / split  # one cache per checkpoint
            ev.cache_predictions(model, root, split, pdir, args.max_sessions)
            errs[(label, split)] = ev.load_split(root, split, pdir, args.max_sessions)
        scales[label] = ev.fit_kappa_scale(errs[(label, "val")].err_deg, errs[(label, "val")].kappa)
        if not quick:
            ckpt.with_name(ckpt.stem + ".calibration.json").write_text(json.dumps(
                {"kappa_scale": scales[label], "fitted_on": "val", "cells": int(errs[(label, "val")].err_deg.size),
                 "method": "maximum likelihood of one kappa scale, direction fixed (temperature scaling)",
                 "date": dt.date.today().isoformat()}, indent=1), encoding="utf-8")
        if not args.no_turned_pod:
            turned[label] = turned_pod(cls, ckpt, args.device)
    labels = [MODELS[k][0] for k in args.models]
    b = {s: baselines(s, args.dataset) for s in ("val", "test")}

    # ---------------------------------------------------------------- tables
    summary = []
    for (label, split), e in errs.items():
        for cal, scale in (("raw", 1.0), ("calibrated", scales[label])):
            summary.append({"split": split, "kappa": cal} | ev.summary_row(label, e, scale))
    summary = pd.DataFrame(summary)
    summary.to_csv(tabs / f"summary{tag}.csv", index=False)

    pod_tab = {}
    for split in ("val", "test"):
        t = pd.DataFrame(index=POD_NAMES)
        for m in EPS_BASELINES:
            t[m] = [base_value(b[split], "eps", m, unit=p) for p in POD_NAMES]
        for label in labels:
            e = errs[(label, split)]
            t[label] = ev.per_unit(e.err_deg, e.pod, POD_NAMES)["median_deg"].to_numpy()
        t.to_csv(tabs / f"per_pod_{split}{tag}.csv", index_label="pod")
        pod_tab[split] = t

    jt_tab = {}
    for split in ("val", "test"):
        t = pd.DataFrame(index=[*TYPE_NAME.values(), "all"])
        for m in DELTA_BASELINES:
            t[m] = [base_value(b[split], "delta", m, unit=f"type:{k}") for k in TYPE_NAME] + [
                base_value(b[split], "delta", m)]
        for label in labels:
            e = errs[(label, split)]
            vals = []
            for k in TYPE_NAME:
                sel = np.isin(e.d_joint, [i for i, j in enumerate(JOINTS) if j.jtype == k])
                vals.append(ev.pooled(e.d_err_deg[sel])["median_deg"])
            t[label] = [*vals, ev.pooled(e.d_err_deg)["median_deg"]]
        t.to_csv(tabs / f"joint_types_{split}{tag}.csv", index_label="joint_type")
        jt_tab[split] = t

    strata_tab = {}
    for sname in ("since_boot_min", "motion", "slip", "suit", "hipsalt"):
        e0 = errs[(labels[0], "test")]
        values = e0.labels[sname]
        t = pd.DataFrame(index=values)
        for m in ("RIGID+B1", "RIGID+GEO"):
            t[m] = [base_value(b["test"], "eps", m, stratum=sname, value=v) for v in values]
        for label in labels:
            e = errs[(label, "test")]
            st = ev.per_stratum(e.err_deg, e.strata[sname], e.labels[sname]).set_index("value")
            t[label] = [st["median_deg"].get(v, np.nan) for v in values]
        t["n_cells"] = [int((e0.strata[sname] == i).sum()) for i in range(len(values))]
        t.to_csv(tabs / f"strata_{sname}_test{tag}.csv", index_label=sname)
        strata_tab[sname] = t

    rel = {}
    for (label, split), e in errs.items():
        for cal, scale in (("raw", 1.0), ("calibrated", scales[label])):
            r = ev.reliability_table(e, scale)
            r.to_csv(tabs / f"reliability_{label}_{split}_{cal}{tag}.csv", index=False)
            rel[(label, split, cal)] = r

    # paired contrasts over subjects (test): the learned models against geometry and each other
    con = None
    subj_path = baseline_file("subjects_test.csv", args.dataset)
    if subj_path.is_file() and not quick:
        pooled_like = {"subject": {}}
        sb = pd.read_csv(subj_path)
        for (target, method), g in sb.groupby(["target", "method"]):
            pooled_like["subject"][(target, method)] = {r.subject: [r.sum_deg, int(r.n)] for r in g.itertuples()}
        for label in labels:
            e = errs[(label, "test")]
            pooled_like["subject"][("eps", label)] = ev.subject_sums(e.err_deg, e.subject, e.subjects)
            pooled_like["subject"][("delta", label)] = ev.subject_sums(e.d_err_deg, e.d_subject, e.subjects)
        pairs = [("eps", la, "RIGID+GEO") for la in labels] + [("delta", la, "GEO-ID") for la in labels]
        if len(labels) == 2:
            pairs.append(("eps", labels[1], labels[0]))
        con = r3.contrasts(pooled_like, pairs, args.n_boot, args.boot_seed)
        con.to_csv(tabs / "contrasts_test.csv", index=False)

    # ---------------------------------------------------------------- figures
    fig_list = []
    for label in labels:
        if histories[label]:
            fig_list.append(plotting.training_curves(histories[label], label,
                                                     figs / f"training_{label.lower().replace('-', '')}{tag}.png",
                                                     select=infos[label]["cfg"].get("select", "nll")))
    if len([h for h in histories.values() if h]) > 1:
        fig_list.append(plotting.validation_comparison(histories, figs / f"training_validation{tag}.png"))
    for split in ("val", "test"):
        refs = {m: v for m in ("RIGID+GEO",) if np.isfinite(v := base_value(b[split], "eps", m))}
        fig_list.append(plotting.error_cdf({la: errs[(la, split)].err_deg for la in labels}, refs,
                                           figs / f"error_cdf_{split}{tag}.png",
                                           f"ε error, {split} split (all pods, valid steps)"))
        methods = [m for m in EPS_BASELINES[1:] if pod_tab[split][m].notna().any()] + labels
        fig_list.append(plotting.per_pod(pod_tab[split], methods, figs / f"per_pod_{split}{tag}.png",
                                         f"median ε error per pod, {split} split"))
        jm = [m for m in DELTA_BASELINES if jt_tab[split][m].notna().any()] + labels
        fig_list.append(plotting.joint_types(jt_tab[split], jm, figs / f"joint_types_{split}{tag}.png",
                                             f"median δ error by joint type, {split} split (H3)"))
        fig_list.append(plotting.reliability_diagram(
            {f"{la} {cal}": rel[(la, split, cal)] for la in labels for cal in ("raw", "calibrated")},
            figs / f"reliability_{split}{tag}.png", f"reliability of κ̂, {split} split (H5)"))
        fig_list.append(plotting.selective_risk({la: selective_curve(errs[(la, split)], scales[la]) for la in labels},
                                                figs / f"selective_risk_{split}{tag}.png",
                                                f"selective risk, {split} split"))
        fig_list.append(plotting.kappa_vs_error({la: kappa_deciles(errs[(la, split)], scales[la]) for la in labels},
                                                figs / f"kappa_vs_error_{split}{tag}.png",
                                                f"does κ̂ track the error? {split} split"))
    sm = [m for m in ("RIGID+B1", "RIGID+GEO") if strata_tab["since_boot_min"][m].notna().any()] + labels
    fig_list.append(plotting.strata_panels({k: strata_tab[k].drop(columns="n_cells") for k in
                                            ("since_boot_min", "slip", "suit")}, sm,
                                           figs / f"strata_test{tag}.png", "median ε error by stratum, test split"))
    mt = strata_tab["motion"]
    mt = mt[mt["n_cells"] >= 20_000].drop(columns="n_cells")
    fig_list.append(plotting.strata_panels({"motion type (≥ 20,000 cells)": mt}, sm, figs / f"motion_test{tag}.png",
                                           "median ε error by motion type, test split"))
    if con is not None:
        fig_list.append(plotting.contrasts_forest(con, figs / "contrasts_test.png",
                                                  "paired contrasts over test subjects (95 % bootstrap)"))

    # ---------------------------------------------------------------- the generated document
    run = (f"Run: {dt.datetime.now().isoformat(timespec='seconds')}; {platform.node()} ({platform.machine()}, Python "
           f"{platform.python_version()}); {time.perf_counter() - t0:.0f} s"
           + (f"; QUICK CHECK on {args.max_sessions} sessions per split, not a result" if quick else "") + ".")
    doc = ["# The learned models: generated results", "", banner(), "", run, "",
           "Generated by `python scripts/make_results_models.py`; the interpretation is in [README.md](README.md).",
           ""]
    doc += ["## 1. The runs", ""]
    rows = []
    for label in labels:
        h = histories[label]
        c = infos[label]["cfg"]
        if args.ckpt_suffix == "_last":  # the history row of the checkpoint evaluated here
            k = h[-1] if h else {}
        else:
            k = kept_check(h, c.get("select", "nll"), "cos" if args.ckpt_suffix == "_cos" else None) or {}
        rows.append([label, infos[label]["checkpoint"], c.get("train_sessions"), c.get("train_windows"),
                     c.get("epochs"), c.get("lr"), c.get("select", "nll"), len(h), h[-1]["step"] if h else "–",
                     f"{h[-1]['seconds'] / 3600:.2f} h" if h else "–", k.get("step", "–"),
                     f2(k.get("val_median_deg")), f2(k.get("val_nll")), f2(k.get("val_nll_scaled"))])
    doc += [md_table(["model", "checkpoint", "train sessions", "train windows", "max epochs", "peak lr", "selection",
                      "checks", "last step", "wall clock", "checkpoint step", "val median there", "val NLL there",
                      "val NLL there, κ scaled"], rows), ""]
    doc += ["## 2. Headline numbers", ""]
    for split in ("val", "test"):
        doc += [f"### {split} split", ""]
        rows = []
        for m in EPS_BASELINES:
            rows.append([m, f2(base_value(b[split], "eps", m)), f2(base_value(b[split], "eps", m, col="mean_deg")),
                         f2(base_value(b[split], "eps", m, col="p95_deg")), f2(base_value(b[split], "eps", m,
                                                                                         unit="HipsAlt")),
                         "–", "–"])
        for label in labels:
            s = summary[(summary["split"] == split) & (summary["model"] == label)]
            raw, cal = s[s["kappa"] == "raw"].iloc[0], s[s["kappa"] == "calibrated"].iloc[0]
            rows.append([label, f2(raw["eps_median_deg"]), f2(raw["eps_mean_deg"]), f2(raw["eps_p95_deg"]),
                         f2(raw["eps_HipsAlt_median_deg"]),
                         f"{100 * raw['cov68']:.0f} % / {100 * raw['cov95']:.0f} %",
                         f"{100 * cal['cov68']:.0f} % / {100 * cal['cov95']:.0f} % (scale {scales[label]:.4g})"])
        doc += [md_table(["ε method", "median", "mean", "P95", "HipsAlt median", "coverage 68/95 % (raw κ)",
                          "coverage 68/95 % (κ scaled on val)"], rows), ""]
        jt = jt_tab[split]
        doc += [md_table(["δ method", *jt.index], [[m, *[f2(v) for v in jt[m]]] for m in jt.columns]), ""]
    doc += ["## 3. Per pod (median ε error, test)", ""]
    pt = pod_tab["test"]
    doc += [md_table(["pod", *pt.columns], [[p, *[f2(v) for v in pt.loc[p]]] for p in pt.index]), ""]
    groups = []
    for m in pt.columns:
        groups.append([m, f2(pt.loc[list(DISTAL), m].mean()), f2(pt.loc[[p for p in pt.index if p not in DISTAL],
                                                                         m].mean())])
    doc += ["Mean of the per-pod medians, far from the pelvis (forearms, hands, shins, feet) and near it (H7):", "",
            md_table(["method", "far end", "near the pelvis"], groups), ""]
    doc += ["## 4. Strata (median ε error, test)", ""]
    for k, t in strata_tab.items():
        doc += [f"**{k}**", "", md_table([k, *t.columns], [[i, *[f2(v) if c != "n_cells" else f"{int(v):,}"
                                                                for c, v in t.loc[i].items()]] for i in t.index]), ""]
    doc += ["## 5. Confidence (H5)", ""]
    rows = []
    for (label, split, cal), r in rel.items():
        rr = r.set_index("nominal")["empirical"]
        rows.append([label, split, cal, *[f"{100 * rr[lv]:.1f} %" for lv in (0.1, 0.5, 0.68, 0.9, 0.95)]])
    doc += [md_table(["model", "split", "κ", "10 %", "50 %", "68 %", "90 %", "95 %"], rows), ""]
    rows = []
    for split in ("val", "test"):
        for label in labels:
            s = summary[(summary["split"] == split) & (summary["model"] == label) & (summary["kappa"] == "calibrated")]
            rows.append([label, split, *[f2(s[f"selective_{f}"].iloc[0]) for f in ("100%", "80%", "50%", "20%")]])
    doc += ["Selective risk: the median error of the most confident steps kept.", "",
            md_table(["model", "split", "100 %", "80 %", "50 %", "20 %"], rows), ""]
    if con is not None:
        doc += ["## 6. Paired contrasts over test subjects", "",
                f"a − b of the per-subject mean |error| (degrees); 95 % bootstrap interval over the subjects "
                f"({args.n_boot:,} resamples); Holm across the {len(con)} contrasts. Negative: a is better.", "",
                md_table(["target", "a", "b", "subjects", "mean", "95 % interval", "p", "p (Holm)"],
                         [[r.target, r.a, r.b, r.n, f2(r.mean), f"{f2(r.lo)} – {f2(r.hi)}", f"{r.p:.4f}",
                           f"{r.p_holm:.4f}"] for r in con.itertuples()]), ""]
    if turned:
        doc += ["## 7. The turned-pod test (model kit)", "",
                "Pod 10 (the left shin) turned alone by γ in a short twin session: the median over the last half of "
                "wrap(ε̂' − ε̂ + γ), which the kit wants within 2°; and the largest median shift of any other pod.",
                "", md_table(["model", *[f"γ = {g}°" for g in ("30", "90", "180")], "other pods, largest"],
                             [[la, *[f2(t.get(g)) for g in ("30", "90", "180")],
                               f2(max(t.get(f"{g}_others_max", np.nan) for g in ("30", "90", "180")))]
                              for la, t in turned.items() if t]), ""]
    ms = {(la, s): 1e3 * errs[(la, s)].predict_seconds / max(errs[(la, s)].steps, 1) for la in labels
          for s in ("val", "test")}
    doc += ["## 8. Compute", "", md_table(["model", "split", "inference ms per 32 Hz step (all 15 pods)"],
                                          [[la, s, f"{v:.3f}"] for (la, s), v in ms.items()]), ""]
    doc += ["## Figures", "", *[f"![{p.stem}](figures/{p.name})" for p in fig_list], ""]
    (out / f"RESULTS_MODELS{tag}.md").write_text("\n".join(doc), encoding="utf-8")
    (tabs / f"run{tag}.json").write_text(json.dumps({"kappa_scales": scales, "turned_pod": turned, "run": run,
                                                     "models": infos}, indent=1), encoding="utf-8")
    print(f"wrote {out / f'RESULTS_MODELS{tag}.md'} and {len(fig_list)} figures in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
