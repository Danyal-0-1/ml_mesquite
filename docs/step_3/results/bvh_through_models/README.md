# One session through the page: no correction, TCN-P and TCN-EVF

> **Twin `5de4440cd537`, AMASS motion. Twin parameters: 2 fitted, 10 measured, 2 datasheet, 5 firmware, 59 assumption.**
> Every number in this folder comes from one simulated session of real human motion (a held-out test subject), drawn
> by the page twin; nothing here is measured on the real suit.

This folder holds one session drawn three ways, so that you can load the files side by side in a BVH
viewer and see what each model's heading correction does to the avatar:

| file | what it is |
|---|---|
| `1_original_no_correction.bvh` | the session as the page drew it, every pod in its own private north (this is B0) |
| `2_tcn_p.bvh` | the same session, every pod reading turned by **TCN-P**'s estimate before the page drew it |
| `3_tcn_evf.bvh` | the same session, every pod reading turned by **TCN-EVF**'s estimate before the page drew it |
| `reference/true_heading_O2.bvh` | extra: turned by the **true** heading (the oracle O2): what a perfect heading estimate draws through this page |
| `reference/baseline_rigid_geo.bvh` | extra: turned by **RIGID+GEO**, the best non-learned baseline |
| `figures/` | the four figures used below |
| `results.json`, `estimates.npz` | every number below, and every method's estimate at every 32 Hz step |
| `scripts/make_bvh_output.py` | the script that made all of it (its log is `run.log` in `outputs/bvh_output/`) |

**Where the files are.** The BVH files, `estimates.npz` and `run.log` are written to `outputs/bvh_output/`, which
git ignores: the BVH files are derived from AMASS motion, whose licence forbids redistribution, and they are larger
than the repository's 5 MB limit. This README, `results.json` and `figures/` are also in git, in
`docs/step_3/results/bvh_through_models/`.

All five BVH files have the same skeleton (22 joints), the same 15,978 frames at
30 frames per second (532.6 s) and the same root path, so a viewer can
play them in sync. Frame 0 is about 39.0 s after the first pod was switched on (the page's recording
start). The files are in the page's frame: +Y up, centimetres (in Blender: File → Import → Motion Capture (.bvh),
with a scale of 0.01).

## 1. Why a twin session, not one of the real recordings

The models do not read a BVH. At every 32 Hz step they read each pod's own report (its orientation in its private
north, its tilt, rate, age and held flag) and the phone's message, as the page receives them
(`mesqsim/learn/features.py`). A BVH is the page's *output*: the pods' readings have already been combined into one
drawn skeleton.

The seven real recordings hold the page's BVH files, OptiTrack's files (Nov 13) and one phone app log (Nov 14), but
not the pods' raw reports or the phone's messages. The converter from a BVH back to virtual pod readings is not
built, and the phone app's private log may not enter a model's inputs (CLAUDE.md rule 10). So no real recording can
go through the models yet.

A twin session has everything: the pods' reports and the phone's messages exactly as the page would receive them,
the page twin (a line-by-line port of the page at mesquite-mocap `87d7c3b`, defects included), and the truth to check
every result against. The BVH files here are what the page would have drawn from these readings.

**The session.** `test_BMLmovi_Subject_12_F_MoSh_v0`: subject `BMLmovi/Subject_12_F_MoSh` of the test split, never seen in training or model
selection; 18,065 steps of 32 Hz (9.41 min). It is the page test's set-up (Step 3 brief §8.3,
`mesqsim/learn/through_page.py`): Nov 14's slips forced, except that the phone is zeroed in the T-pose on the belt,
as the procedure asks.
- both left-leg pods (LeftUpLeg and LeftLeg) restarted 27.9 s after Start, after the box: they pick a
  new north wherever they face then;
- the new suit (binary wire), the velvet tree, the pelvis pod (HipsAlt) present;
- the phone's automatic Zero at 16.0 s and the requested Zero in the T-pose at 36.0 s;
  the page's Set T-pose at 37.5 s; the recording from 39.0 s to
  566.25 s.

## 2. What happens, with a little math

**The heading to estimate.** Pod $i$ reports $\hat R_i = Y(-\psi_i)\,R_i$: its true orientation $R_i$ seen from its
private north $\psi_i$, where $Y(\alpha)$ turns by $\alpha$ about the vertical. The phone reports in its own north
$\psi_{ph}$. Each model estimates every pod's heading relative to the phone,
$\varepsilon_i = \mathrm{wrap}(\psi_i - \psi_{ph})$, at every 32 Hz step, from the inputs that had arrived by then.

**The correction.** Every pod reading is turned at its arrival by the latest estimate (the phone never):

$$\tilde q_i(t) = Y\big(\hat\varepsilon_i(t) + c\big)\,\hat q_i(t),\qquad c = -90^\circ .$$

$c$ is the page's constant turn between the phone's frame and a pod's (velvet tree, `PHONE_TO_POD_RAD`). With the
true heading, $Y(\varepsilon_i + c)\,Y(-\psi_i) = Y(c - \psi_{ph})$: every pod lands in the phone's north, so all
bones are drawn in one world.

**How the page draws.** At Set T-pose the page stores each pod's reading, and afterwards it draws each bone from the
change since then, reading · (T-pose reading)⁻¹. With the correction,

$$\tilde q_i(t)\,\tilde q_i(T)^{-1} = Y\big(\hat\varepsilon_i(t) + c\big)\;\hat q_i(t)\,\hat q_i(T)^{-1}\;Y\big(-\hat\varepsilon_i(T) - c\big).$$

So the drawing depends on the estimate **now** and on the estimate **at the T-pose snapshot**. An estimate that is
wrong by $e_i$ at the snapshot leaves that error in every later frame of the bone, even after the estimate is right.
Sections 4 and 5 show that this matters here.

**Why the original looks partly right.** Without a correction every bone is drawn in its own pod's north. The pods
that booted together in the box share almost one north, so most of the body moves consistently. The two restarted
left-leg pods do not, so the left leg's swing is drawn turned.

## 3. How accurate the estimates are on this session

Absolute heading error $|\mathrm{wrap}(\hat\varepsilon - \varepsilon)|$ in degrees, over every valid 32 Hz step of the
15 pods (247,396 pod-steps). The test-split columns are the table you gave (all 72 test sessions,
`docs/step_3/results/RESULTS_MODELS.md`):

| method | this session: median | mean | P95 | test split: median | mean | P95 |
|---|---|---|---|---|---|---|
| B0 | 92.31 | 89.79 | 142.75 | 83.25 | 86.81 | 171.75 |
| RIGID+B1 | 31.86 | 37.79 | 102.46 | 43.25 | 60.24 | 165.25 |
| RIGID+GEO | 28.17 | 42.27 | 143.07 | 29.69 | 50.17 | 159.75 |
| TCN-P | 15.37 | 18.71 | 46.89 | 20.58 | 41.32 | 146.74 |
| TCN-EVF | 11.05 | 14.40 | 34.55 | 10.99 | 21.88 | 95.63 |

- The ranking is the same as on the whole test split. TCN-EVF's median on this session (11.05°)
  is close to its test-split median (10.99°). TCN-P and the chained baselines do somewhat better here
  than on average.
- From one minute after the Set T-pose on, TCN-EVF's median is 10.93° and TCN-P's
  15.55°.
- **Big errors.** From 10 s after the Set T-pose on, TCN-P is off by more than 90° on 678 of
  232,905 pod-steps; TCN-EVF on 0.
- **Confidence** (κ scaled by each model's validation calibration, 0.6761 and
  0.2256):
  - the 95 % intervals cover 98.4 % (TCN-P) and 97.6 %
    (TCN-EVF) of the errors;
  - the 68 % intervals cover 71.5 % and 73.9 %;
  - the models flag a step uncertain (κ < 4, about 29° of spread) on 31.5 % and
    7.7 % of the steps.

![per-pod error](figures/per_pod_error.png)

![ε over time](figures/eps_over_time.png)

## 4. What the drawings show

Two measures, both computed on the BVH files:
- **Φ3 and Φ7, with the recordings' own code** (`mesqsim/real/stats.py`), drawn minus truth while walking:
  - Φ3 is the direction each shin swings relative to the drawn hips' facing; Step 3 brief §8.3 asks for ±15°.
  - Φ7 is the walking direction minus the facing; the target is ±20°.
- **Drawn bone against the true-heading drawing.** For each of the 14 pod-carrying bones, the angle between
  its orientation in a file and in `reference/true_heading_O2.bvh`. The table gives the median over the frames and
  bones.

| drawing | file | Φ3 left shin | Φ3 right shin | Φ7 | pod bones vs true-heading drawing (median) |
|---|---|---|---|---|---|
| original (no correction) | `1_original_no_correction.bvh` | -49.3 | -6.5 | +4.1 | 40.0 |
| TCN-P | `2_tcn_p.bvh` | +16.8 | +15.9 | -10.9 | 20.6 |
| TCN-EVF | `3_tcn_evf.bvh` | +2.1 | +12.4 | -22.2 | 20.9 |
| true ε (reference) | `reference/true_heading_O2.bvh` | -19.8 | -18.9 | +2.1 | 0 (the reference itself) |
| RIGID+GEO (reference) | `reference/baseline_rigid_geo.bvh` | +21.5 | -95.1 | +37.9 | 89.8 |

![drawn bones](figures/drawn_bones_vs_true_heading.png)

| bone | original | RIGID+GEO | TCN-P | TCN-EVF |
|---|---|---|---|---|
| Head | 24.6 | 104.0 | 22.7 | 22.9 |
| Spine | 27.5 | 80.9 | 22.8 | 17.6 |
| LeftArm | 115.9 | 66.1 | 16.4 | 10.9 |
| LeftForeArm | 133.0 | 81.1 | 51.3 | 37.0 |
| LeftHand | 137.9 | 96.5 | 77.1 | 68.9 |
| RightArm | 147.8 | 104.7 | 24.2 | 32.6 |
| RightForeArm | 133.9 | 58.2 | 21.1 | 9.6 |
| RightHand | 155.7 | 81.0 | 62.0 | 55.5 |
| LeftUpLeg | 15.6 | 76.3 | 14.8 | 11.5 |
| LeftLeg | 22.2 | 122.7 | 22.9 | 34.8 |
| LeftFoot | 11.6 | 120.5 | 14.0 | 17.1 |
| RightUpLeg | 21.5 | 89.1 | 16.0 | 9.7 |
| RightLeg | 21.1 | 104.4 | 3.8 | 3.9 |
| RightFoot | 33.4 | 109.7 | 8.8 | 24.8 |

**Reading it.**
- **The restarted left leg is the visible defect of the original.** Its shin swings 49°
  off. TCN-P brings it to +16.8° and TCN-EVF to
  +2.1°.
- **Both networks halve the distance to the true-heading drawing:** 20.6° (TCN-P) and
  20.9° (TCN-EVF), against 40.0°
  uncorrected. RIGID+GEO makes it worse (89.8°).
- **The networks also turn the parts the original drew well.** Every pod moves into the phone's world, together with
  the error frozen at the T-pose. The right shin goes from -6.5°
  to +15.9° (TCN-P) and +12.4° (TCN-EVF).
  Φ7 goes from +4.1° to -10.9° and
  -22.2°, because the hips follow the pelvis pod's frozen error.
- **Even the true heading leaves an error here.** Its shins are at -19.8°
  and -18.9° (Φ7 +2.1°): the phone's and the page's own error on this session, which no
  heading correction removes. TCN-EVF's left shin lands closer to the truth (+2.1°) only because its own errors happen
  to offset part of it; judged against the true-heading drawing, its left shin is 34.8° away (bone table).
- **TCN-EVF's better heading barely shows in the drawing on this session.** Its estimate is more accurate (Section 3),
  but the drawing also keeps each pod's error at the T-pose snapshot, and there the two networks were about equally
  wrong (21.3° and 23.5° on average over the pods; Section 5).

### Where to look in the viewer (times from the start of the BVH)
- **All files:** the left leg. In `1_original_no_correction.bvh` it swings in a turned direction while walking; in the
  corrected files it swings with the right leg.
- **`2_tcn_p.bvh`:** TCN-P's estimate is off by more than 90° for a second or more at 67–74 s (RightArm, RightFoot); 155–162 s (RightArm, RightHand); 223–230 s (LeftFoot, LeftHand, LeftLeg, RightArm, RightFoot, RightLeg); 520–526 s (LeftHand). Expect
  those bones to spin there. `3_tcn_evf.bvh` has no such moment.
- **Hands:** they are the bones furthest from the true-heading drawing in both corrected files (55–77°, table above).
  Their estimates were 43–68° off at the T-pose snapshot (Section 5).

## 5. Why the T-pose snapshot matters here

The phone's requested Zero at 36.0 s turned the phone's north, so every true ε jumped at once,
1.5 s before the page's Set T-pose at 37.5 s. The networks
took several seconds to follow; RIGID+GEO had no information yet (its output stays at 0 until about 42 s).
Averaged over the 15 pods, the error frozen at the snapshot is 21.3° for TCN-P,
23.5° for TCN-EVF and 85.6° for RIGID+GEO. The page stored each
pod's reading turned by the estimate of that moment:

| pod | B0 | RIGID+GEO | TCN-P | TCN-EVF | TCN-P at the snapshot | TCN-EVF at the snapshot | RIGID+GEO at the snapshot |
|---|---|---|---|---|---|---|---|
| Head | 142.7 | 25.5 | 18.6 | 9.4 | -4.5 | -14.0 | +124.9 |
| Spine | 26.3 | 38.1 | 13.7 | 5.4 | -9.3 | -14.3 | +45.3 |
| HipsAlt | 79.3 | 8.5 | 11.6 | 9.1 | -27.2 | -31.4 | +83.8 |
| LeftArm | 49.0 | 35.3 | 15.5 | 11.6 | -2.0 | +10.1 | +43.9 |
| LeftForeArm | 70.4 | 33.7 | 32.3 | 20.7 | -29.7 | -23.9 | +66.8 |
| LeftHand | 107.8 | 38.5 | 23.0 | 15.7 | -67.7 | -64.6 | +82.7 |
| RightArm | 91.0 | 12.0 | 23.1 | 27.1 | -17.7 | -27.5 | +105.4 |
| RightForeArm | 39.0 | 27.3 | 10.9 | 9.0 | +21.1 | -6.4 | +46.1 |
| RightHand | 77.2 | 11.0 | 25.3 | 28.0 | +56.4 | +43.2 | +80.9 |
| LeftUpLeg | 123.5 | 43.5 | 18.3 | 10.1 | +4.9 | -2.9 | +117.9 |
| LeftLeg | 115.9 | 126.7 | 16.9 | 15.9 | -36.9 | -48.5 | +101.8 |
| LeftFoot | 95.1 | 142.4 | 9.7 | 5.0 | -3.9 | -15.9 | +88.2 |
| RightUpLeg | 71.5 | 21.0 | 9.2 | 4.1 | -7.0 | -7.4 | +75.7 |
| RightLeg | 106.1 | 15.9 | 10.8 | 10.4 | -9.4 | -11.0 | +99.3 |
| RightFoot | 140.0 | 17.7 | 15.4 | 8.5 | -22.0 | -31.7 | +121.6 |

The first four columns are the median absolute error over the session. The last three are the **signed** error at the
snapshot step, in degrees.

![first three minutes](figures/eps_first_3_min.png)

**What this suggests for using the models live** (not tested here). Zero the phone, wait until the estimates have
settled (the models' κ above the uncertain threshold), and only then press Set T-pose. Or let the page re-apply the
current estimate to its stored T-pose readings. The first is a procedure change; the second would be a change to the
page, which this repository does not make.

## 6. Validity checks

- **The original is the page's own drawing, unchanged.** `1_original_no_correction.bvh` is byte for byte the page
  twin's output for this session (`original_equals_page_twin_output: true`).
- **Reproducible.** The whole run was repeated. All five BVH files had the same MD5 sums, and `results.json` was the
  same except for the run time.
- **Causal.** Each model's estimate at steps 4,516, 9,032 and 13,548 was recomputed from the session cut at
  that step. It changed by 0.00° (TCN-P) and 0.00°
  (TCN-EVF): the estimates use no future input, as live.
- **No truth in the inputs.** The models received only the session's inputs (`x_pod`, `x_joint`, `x_phone`,
  `x_pod_phone` and the two state arrays). The truth was read afterwards, only to score them.
- **The trained weights, as reported.** The kept checkpoints `tcnp_part1_seed0.pt` and
  `evf_part1_seed0.pt`, with the κ scales of their validation calibration.
- **Consistent with the test split.** The methods rank as on the 72 test sessions, and TCN-EVF's median is within
  0.1° of its test median.
- **The reference is the truth.** O2's heading error is 0.00° at every step. The root, which the
  phone drives and no correction turns, is drawn at the same height (95.3 cm)
  in every file.

## 7. Limits

- **One session of one held-out subject.** The drawing measures vary from session to session. Over the 12 sessions of
  the page test, the true heading kept both shins within ±15° in 7 of 12 (`docs/RESULTS_STEP3.md` §4). The heading
  errors of Section 3 are the more stable measure.
- **The twin, not the suit.** 59 of the twin's 78 parameters are assumptions.
- **The page's own defects are drawn in every file:** for example the halved root (`docs/RESULTS_STEP3.md` §5). A heading
  correction turns pods about the vertical and cannot fix them.
- **Seed 0 only:** one training run per model.

## 8. Reproduce

With `MESQ_DATA_DIR` and `MESQ_OUTPUT_DIR` set (`twin_v1`, AMASS, SMPL+H and both kept checkpoints present):

```bash
python scripts/make_bvh_output.py     # 4-7 minutes; writes outputs/bvh_output/ (all but this README)
```

A repeated run gives byte-identical BVH files, figures and `estimates.npz`. Copy `README.md`, `results.json` and
`figures/` to `docs/step_3/results/bvh_through_models/` to update the summary in git.

Repository commit `a08d7a0` (the code the run used); twin config hash `ac143fff6192` for this session's
conditions; Python 3.11.15.
