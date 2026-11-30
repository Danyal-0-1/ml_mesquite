"""Draw one held-out twin session through the page twin with and without the trained models' heading corrections.

What it does (Step 3 brief §8.3, mesqsim/learn/through_page.py, extended to the two trained networks):
1. Regenerates the first test subject's first session (test_BMLmovi_Subject_12_F_MoSh_v0) with Nov 14's slips (both
   left-leg pods restarted after the box, the velvet tree, the new suit, HipsAlt present), but the phone zeroed in the
   T-pose on the belt, as the procedure asks (``page_rows(..., zero_at_start=False)``).
2. Estimates every pod's heading relative to the phone, ε̂, with B0, RIGID+B1, RIGID+GEO (the baselines), TCN-P and
   TCN-EVF (the kept checkpoints, κ scaled by their validation calibration). The models see only the session's inputs;
   the truth (O2) is read only to score them.
3. Draws the session with the page twin: as recorded (no correction), and with every pod reading turned by
   Y(ε̂ + c) for TCN-P, TCN-EVF, the true ε (O2, a reference) and RIGID+GEO (the best baseline, a reference).
4. Measures: ε errors against the twin's truth; the drawn BVHs with the recordings' own code (Φ3, Φ7); and every
   pod bone's drawn orientation against the drawing made with the true ε.

Run (MESQ_DATA_DIR and MESQ_OUTPUT_DIR set; twin_v1, AMASS, SMPL+H and both kept checkpoints present):
    python scripts/make_bvh_output.py [--out DIR]       # default outputs/bvh_output/, which git ignores
The BVH files are derived from AMASS motion (licence: no redistribution) and stay out of git; the summary
(results.json, figures/ and the report README.md) is copied to docs/step_3/results/bvh_through_models/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mesqsim.body import PODS  # noqa: E402
from mesqsim.config import load_config  # noqa: E402
from mesqsim.conventions import wrap_rad  # noqa: E402
from mesqsim.learn.contract import SessionInputs, causality_error  # noqa: E402
from mesqsim.learn.models import TCNEVFP, TCNP  # noqa: E402
from mesqsim.learn.store import build_session  # noqa: E402
from mesqsim.learn.through_page import PHONE_TO_POD_RAD, _measures, corrected_bvh, page_rows  # noqa: E402
from mesqsim.paths import REPO_ROOT, output_dir  # noqa: E402
from mesqsim.real.bvh import forward_kinematics, read_bvh  # noqa: E402
from mesqsim.results_step2 import coverage  # noqa: E402
from mesqsim.results_step3 import session_estimates  # noqa: E402
from mesqsim.twin.config import load_twin_config  # noqa: E402

POD_NAMES = [p.name for p in sorted(PODS, key=lambda p: p.id)]
FILES = {  # variant -> (file, ε̂ source)
    "original (no correction)": "1_original_no_correction.bvh",
    "TCN-P": "2_tcn_p.bvh",
    "TCN-EVF": "3_tcn_evf.bvh",
    "true ε (O2, reference)": "reference/true_heading_O2.bvh",
    "RIGID+GEO (best baseline, reference)": "reference/baseline_rigid_geo.bvh",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def banner() -> str:
    cfgt = load_twin_config()
    labels = Counter(leaf.get("label") for _, leaf in cfgt.leaves())
    parts = ", ".join(f"{labels.get(k, 0)} {k}" for k in ("fitted", "measured", "datasheet", "firmware", "assumption"))
    return f"Twin `{cfgt.hash()[:12]}`, AMASS motion. Twin parameters: {parts}."


def err_deg(theta: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.degrees(np.abs(wrap_rad(np.asarray(theta, float) - np.asarray(truth, float))))


def stats(e: np.ndarray) -> dict:
    return {"median": float(np.median(e)), "mean": float(np.mean(e)), "p95": float(np.percentile(e, 95)),
            "n": int(e.size)}


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(q1 * q2, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "bvh_output",
                    help="folder for the BVH files, estimates, figures and results.json")
    out = ap.parse_args(argv).out.resolve()
    t_start = time.perf_counter()
    (out / "reference").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    root = output_dir() / "datasets" / "twin_v1"
    row, cond = page_rows(root, "test", n=1, zero_at_start=False)[0]
    log(f"session {row['id']} ({row['steps']} steps stored in twin_v1), suit {cond['suit']}")

    cfgt0, cfg1 = load_twin_config(), load_config(REPO_ROOT / "configs" / "default.yaml")
    t0 = time.perf_counter()
    built = build_session(row, cond, cfgt0, cfg1, row.get("length_min"), keep_session=True, page=True)
    log(f"twin session regenerated with the page twin in {time.perf_counter() - t0:.0f} s")
    s, a = built["session"], built["arrays"]
    cfgt = cfgt0.with_overrides(cond["twin"])
    t_grid = np.asarray(a["t_s"], float)
    truth = np.asarray(a["y_eps"], float)                     # read only to score (the scorer's role)
    valid = np.asarray(a["valid_eps"], bool)

    t0 = time.perf_counter()
    _, eps = session_estimates(built, cfg1, geo=True)
    log(f"baselines (B0, RIGID+B1, RIGID+GEO, O2) in {time.perf_counter() - t0:.0f} s")

    inputs = SessionInputs(*(np.asarray(a[k]) for k in ("t_s", "x_pod", "x_joint", "x_phone", "x_pod_phone",
                                                         "state_pod", "state_phone")), attrs=dict(built["attrs"]))
    models, preds, causal = {"TCN-P": TCNP(), "TCN-EVF": TCNEVFP()}, {}, {}
    n = inputs.steps
    for name, m in models.items():
        t0 = time.perf_counter()
        preds[name] = m.predict(inputs)
        dt = time.perf_counter() - t0
        causal[name] = float(np.degrees(causality_error(m, inputs, [n // 4, n // 2, 3 * n // 4])))
        log(f"{name}: {m.checkpoint.name}, κ scale {m.kappa_scale:.4f}, {dt:.2f} s for {n} steps; "
            f"causality error {causal[name]:.2e}°")

    est = {"B0": eps["B0"][0], "RIGID+B1": eps["RIGID+B1"][0], "RIGID+GEO": eps["RIGID+GEO"][0],
           "TCN-P": preds["TCN-P"].theta_rad, "TCN-EVF": preds["TCN-EVF"].theta_rad, "O2": eps["O2"][0]}
    errors = {k: err_deg(v, truth) for k, v in est.items()}
    session_stats = {k: stats(e[valid]) for k, e in errors.items()}
    per_pod = {k: {POD_NAMES[i]: (float(np.median(e[valid[:, i], i])) if valid[:, i].any() else None)
                   for i in range(15)} for k, e in errors.items()}  # fmt: skip
    cover = {k: coverage(errors[k][valid], np.asarray(preds[k].kappa, float)[valid]) for k in ("TCN-P", "TCN-EVF")}
    uncertain = {k: float(np.asarray(preds[k].uncertain, bool)[valid].mean()) for k in ("TCN-P", "TCN-EVF")}

    # The page keeps a snapshot of every pod at its Set T-pose, already turned by the estimate of that moment, and
    # draws each bone from (reading now) · (snapshot)⁻¹: the estimate's error at the snapshot stays in the drawing.
    page_t = {k: float(s.plan.page[k]) for k in ("set_tpose_s", "record_on_s", "record_off_s")}
    k_tpose = int(np.searchsorted(t_grid, page_t["set_tpose_s"], side="right")) - 1
    signed = {k: np.degrees(wrap_rad(np.asarray(v, float) - truth)) for k, v in est.items()}
    at_tpose = {k: {POD_NAMES[i]: (float(signed[k][k_tpose, i]) if valid[k_tpose, i] else None) for i in range(15)}
                for k in ("RIGID+GEO", "TCN-P", "TCN-EVF")}  # fmt: skip
    late = t_grid >= page_t["set_tpose_s"] + 60.0             # from one minute after the Set T-pose on
    later_median = {k: stats(errors[k][valid & late[:, None]]) for k in ("RIGID+GEO", "TCN-P", "TCN-EVF")}
    np.savez_compressed(out / "estimates.npz", t_s=t_grid, valid=valid, pods=np.array(POD_NAMES),
                        **{k.replace("+", "_").replace("-", "_"): np.asarray(v, np.float32) for k, v in est.items()},
                        kappa_TCN_P=np.asarray(preds["TCN-P"].kappa, np.float32),
                        kappa_TCN_EVF=np.asarray(preds["TCN-EVF"].kappa, np.float32))  # fmt: skip

    # The drawings: the page twin redraws the session; every pod reading turned by Y(ε̂ + c) at its arrival.
    sources = {"original (no correction)": None, "TCN-P": est["TCN-P"], "TCN-EVF": est["TCN-EVF"],
               "true ε (O2, reference)": est["O2"], "RIGID+GEO (best baseline, reference)": est["RIGID+GEO"]}
    bvh_text, measures, files = {}, {}, {}
    for name, e in sources.items():
        t0 = time.perf_counter()
        bvh_text[name] = corrected_bvh(s, cfgt, "as_is", e, t_grid)
        path = out / FILES[name]
        path.write_text(bvh_text[name], encoding="utf-8", newline="\n")
        measures[name] = _measures(bvh_text[name], s.truth)
        files[name] = {"file": FILES[name], "bytes": path.stat().st_size}
        log(f"drew {FILES[name]} in {time.perf_counter() - t0:.0f} s")
    same_as_page = bvh_text["original (no correction)"] == s.bvh

    # Every pod bone's drawn orientation against the drawing made with the true ε.
    fk = {name: forward_kinematics(read_bvh(out / f)) for name, f in FILES.items()}
    bv = read_bvh(out / FILES["original (no correction)"])
    bones = [b for b in POD_NAMES if b in bv.names]
    ref = fk["true ε (O2, reference)"][1]
    drawn = {}
    for name in FILES:
        if name.startswith("true"):
            continue
        rot = fk[name][1]
        drawn[name] = {b: float(np.median(quat_angle_deg(rot[:, bv.index(b)], ref[:, bv.index(b)]))) for b in bones}
        drawn[name]["all pod bones"] = float(np.median(np.concatenate(
            [quat_angle_deg(rot[:, bv.index(b)], ref[:, bv.index(b)]) for b in bones])))
    bvh_info = {"frames": bv.n_frames, "frame_time_s": bv.frame_time_s, "duration_s": bv.duration_s,
                "joints": len(bv.joints), "pod_bones_in_file": bones}

    # Figures.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mesqsim.plotstyle import SERIES, apply

    apply()
    col = {"RIGID+GEO": SERIES[2], "TCN-P": SERIES[0], "TCN-EVF": SERIES[1], "truth": "#0b0b0b",
           "original (no correction)": "#898781"}
    # 1. per-pod median error on this session
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(15)
    for j, k in enumerate(("RIGID+GEO", "TCN-P", "TCN-EVF")):
        vals = [per_pod[k][p] if per_pod[k][p] is not None else np.nan for p in POD_NAMES]
        ax.bar(x + (j - 1) * 0.27, vals, 0.27, label=k, color=col[k])
    ax.set_xticks(x, POD_NAMES, rotation=40, ha="right")
    ax.set_ylabel("median |ε̂ − ε| (deg)")
    ax.set_title(f"per-pod heading error on this session ({row['id']})")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "per_pod_error.png", dpi=150)
    plt.close(fig)
    # 2. ε over time for the two shins (the left one restarted after the box) and the right hand
    tm = t_grid / 60.0
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, pod in zip(axes, ("LeftLeg", "RightLeg", "RightHand"), strict=True):
        i = POD_NAMES.index(pod)
        v = valid[:, i]
        ax.plot(tm[v], np.degrees(truth[v, i]), ".", ms=1.2, color=col["truth"], label="true ε")
        for k in ("TCN-P", "TCN-EVF"):
            ax.plot(tm[v], np.degrees(np.asarray(est[k])[v, i]), ".", ms=1.0, color=col[k], label=k, alpha=0.6)
        ax.axvline(page_t["set_tpose_s"] / 60.0, color="#898781", lw=0.8, ls="--")
        ax.set_ylabel(f"{pod}\nε (deg)")
        ax.set_ylim(-185, 185)
        ax.set_yticks([-180, -90, 0, 90, 180])
    axes[0].text(page_t["set_tpose_s"] / 60.0, 160, " Set T-pose", color="#898781", fontsize=8)
    axes[0].legend(frameon=False, ncol=3, markerscale=8, loc="upper right")
    axes[-1].set_xlabel("time since Start, the first pod's power-on (min)")
    fig.suptitle("each pod's heading relative to the phone: truth and the two networks (valid steps)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "eps_over_time.png", dpi=150)
    plt.close(fig)
    # 2b. the first three minutes: the phone's Zeros, the left-leg restart and the Set T-pose
    early = t_grid <= 180.0
    lr = json.loads(built["info"]["slips"]).get("limb_restart") or {}
    marks = [(z["t_s"], "phone Zero", ":") for z in s.meta.get("zeros", [])]
    if lr.get("t_s") is not None:
        marks.append((lr["t_s"], "left-leg pods restarted", "-."))
    marks.append((page_t["set_tpose_s"], "page's Set T-pose (snapshot)", "--"))
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, pod in zip(axes, ("LeftLeg", "RightLeg", "HipsAlt"), strict=True):
        i = POD_NAMES.index(pod)
        v = valid[:, i] & early
        ax.plot(t_grid[v], np.degrees(truth[v, i]), "-", lw=1.6, color=col["truth"], label="true ε")
        for k in ("RIGID+GEO", "TCN-P", "TCN-EVF"):
            ax.plot(t_grid[v], np.degrees(np.asarray(est[k])[v, i]), "-", lw=1.0, color=col[k], label=k)
        for j, (tm_s, lab, ls) in enumerate(marks):
            first = lab not in [m[1] for m in marks[:j]]
            ax.axvline(tm_s, color="#5c5b56", lw=0.9, ls=ls, label=lab if first else None)
        ax.set_ylabel(f"{pod}\nε (deg)")
        ax.set_ylim(-185, 185)
        ax.set_yticks([-180, -90, 0, 90, 180])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", fontsize=8)
    axes[-1].set_xlabel("time since Start, the first pod's power-on (s)")
    fig.suptitle("the first three minutes: what each method estimated when the page took its T-pose snapshot")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "figures" / "eps_first_3_min.png", dpi=150)
    plt.close(fig)
    # 3. drawn bones against the drawing with the true ε
    fig, ax = plt.subplots(figsize=(10, 3.6))
    names = ["original (no correction)", "RIGID+GEO (best baseline, reference)", "TCN-P", "TCN-EVF"]
    short = {"original (no correction)": "original", "RIGID+GEO (best baseline, reference)": "RIGID+GEO"}
    xb = np.arange(len(bones))
    for j, k in enumerate(names):
        c = col.get(short.get(k, k), col.get(k))
        ax.bar(xb + (j - 1.5) * 0.2, [drawn[k][b] for b in bones], 0.2, label=short.get(k, k), color=c)
    ax.set_xticks(xb, bones, rotation=40, ha="right")
    ax.set_ylabel("median angle (deg)")
    ax.set_title("each drawn pod bone against the same bone drawn with the true ε")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(out / "figures" / "drawn_bones_vs_true_heading.png", dpi=150)
    plt.close(fig)

    commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    result = {
        "banner": banner(), "session": row["id"], "subject": built["attrs"]["subject"],
        "steps": int(n), "length_min": float((t_grid[-1] - t_grid[0]) / 60.0),
        "slips": json.loads(built["info"]["slips"]), "suit": cond["suit"], "phone_zero": "in the T-pose (on the belt)",
        "repo_commit": commit, "page_twin": "ported from mesquite-mocap 87d7c3b (mesqsim/twin/page.py)",
        "config_hash": s.meta.get("config_hash"), "phone_zeros": s.meta.get("zeros"),
        "checkpoints": {k: m.checkpoint.name for k, m in models.items()},
        "kappa_scale": {k: m.kappa_scale for k, m in models.items()},
        "phone_to_pod_rad": PHONE_TO_POD_RAD,
        "eps_session_stats_deg": session_stats, "eps_per_pod_median_deg": per_pod,
        "coverage_scaled": {k: {str(lv): v for lv, v in c.items()} for k, c in cover.items()},
        "uncertain_share": uncertain, "causality_error_deg": causal,
        "page_times_s": page_t, "tpose_step": k_tpose, "tpose_step_time_s": float(t_grid[k_tpose]),
        "signed_error_at_tpose_deg": at_tpose, "eps_stats_from_1_min_after_tpose_deg": later_median,
        "page_measures": measures, "drawn_vs_true_heading_median_deg": drawn,
        "bvh": bvh_info, "files": files, "original_equals_page_twin_output": bool(same_as_page),
        "runtime_s": float(time.perf_counter() - t_start), "python": sys.version.split()[0],
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    log(f"wrote {out / 'results.json'}; total {result['runtime_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
