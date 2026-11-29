# Step 3 results: the twin, its data, and the numbers to beat (val split)

> **Twin `5de4440cd537`, AMASS motion.** Twin parameters: 2 fitted, 10 measured, 2 datasheet, 5 firmware, 59 assumption. Every number below is a twin number unless it says otherwise; the seven recordings are described, not tested.

Run: 2026-11-29T09:21:38; commit unknown; HIDA-4227519 (arm64, Python 3.11.16); 2 workers; 6581 s.

## 1. The calibration (S3-M6)

ABC by rejection (Beaumont et al. 2002) on the calibration recordings: 200 prior draws, the closest 20 kept (distance: MAD-scaled RMS over the core statistics; best 2.02, median 2.46).

| parameter | prior | posterior median | 90 % interval | width vs prior |
|---|---|---|---|---|
| `twin.sensors.gyro_bias_sigma_deg_per_min` | [0.02, 2.0] | 0.1152 | 0.0255 – 0.618 | 77 % |
| `twin.sensors.gyro_bias_walk_deg_s_sqrt_s` | [0.0001, 0.1] | 0.001825 | 0.0001393 – 0.01389 | 74 % |
| `twin.sensors.gyro_scale_max` | [0.0, 0.03] | 0.01937 | 0.002702 – 0.02833 | 95 % |
| `twin.fusion.vqf_tau_acc_s` | [0.1, 10.0] | 1.892 | 0.3567 – 7.684 | 74 % |
| `step1:error_model.box_slot_deg` | [0.5, 30.0] | 4.042 | 0.5585 – 16.4 | 92 % |
| `twin.wire.json_decimals` | choice | {'2': 1, '3': 3, '4': 8, '5': 5, '6': 3} | – | – |
| `twin.wire.json_decimals@suit_2026_11_04` | choice | {'2': 8, '3': 2, '4': 2, '5': 1, '6': 7} | – | – |
| `twin.procedure.p_limb_restart` | [0.0, 1.0] | 0.3967 | 0.08213 – 0.8719 | 88 % |
| `twin.procedure.p_zero_at_start` | [0.0, 1.0] | 0.7494 | 0.212 – 0.9298 | 80 % |
| `twin.procedure.p_camera_mismatch` | [0.0, 1.0] | 0.5801 | 0.1109 – 0.8534 | 82 % |

**Predictive checks** (every recording, core statistics inside the 90 % posterior predictive interval): twin 26 of 42, Step 1's simulator 14 of 42.

**Classifier two-sample test** (real 10 s BVH windows against simulated ones, leave one recording out): AUC twin 0.366 (0.312 – 0.419), Step 1 0.656 (0.603 – 0.707).

**Gate G-T** passes: the twin covers at least as many core statistics as Step 1's simulator, and its AUC is not higher.

## 2. The data (S3-M7)

| split | subjects | sessions | hours | draws per subject | old suit | no HipsAlt |
|---|---|---|---|---|---|---|
| train | 173 | 519 | 152.3 | 3 | 49 % | 16 % |
| val | 37 | 74 | 26.4 | 2 | 46 % | 15 % |
| test | 36 | 72 | 21.7 | 2 | 38 % | 19 % |

88 files, 19.42 GB; `MANIFEST.csv` SHA-256 `f65b7ee61cea591c…`; feature version 1; drawn from the calibration `twin_calibration_g4a03aeb-dirty`.

**Coverage** (training windows of 18 s whose 10 s loss regions tile each session, per pod or joint type × motion type × time since boot): 864 strata, 743 under 1,000. The least-covered unit per cell:

| motion | 0-5 min | 15-35 min | 5-15 min |
|---|---|---|---|
| arm | 2 | 7 | 12 |
| arm_forward | 6 | 0 | 0 |
| bend | 9 | 18 | 36 |
| jump | 1 | 4 | 2 |
| kick | 5 | 0 | 2 |
| leg_side | 6 | 0 | 0 |
| leg_swing | 3 | 0 | 0 |
| other | 4482 | 5060 | 7984 |
| preparation | 526 | 0 | 0 |
| squat | 7 | 0 | 0 |
| stairs | 35 | 6 | 62 |
| still | 1730 | 2088 | 3060 |
| tpose | 217 | 183 | 345 |
| turn | 101 | 52 | 93 |
| turn_spot | 3 | 0 | 0 |
| walk | 163 | 168 | 205 |

## 3. The numbers to beat (§8.1, §8.2)

Every test session of the dataset (74 sessions of 37 held-out subjects, 3,037,218 steps of 32 Hz) simulated again from its seed and conditions. |wrap(θ̂ − θ)| in degrees on valid steps outside the `transition` blends, pooled over steps and units (medians exact to the 0.02° histogram bin). ¹ uses simulator truth.

### 3.1 δ per joint

| method | median | mean | P95 | median 2-DoF | median 3-DoF | median hinge | coverage 68 % / 95 % |
|---|---|---|---|---|---|---|---|
| B0 | 22.65 | 41.73 | 149.25 | 24.59 | 20.83 | 22.61 | – |
| B1 | 22.65 | 41.74 | 149.25 | 24.59 | 20.83 | 22.59 | – |
| O1 ¹ | 12.03 | 33.87 | 141.75 | 16.77 | 9.51 | 10.59 | – |
| O2 ¹ | 0.01 | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 | – |
| GEO-ID | 12.97 | 29.53 | 128.75 | 13.91 | 13.45 | 10.41 | 26 % / 44 % |

### 3.2 ε per pod (relative to the phone)

| method | median | mean | P95 | median HipsAlt (the root link) | coverage 68 % / 95 % |
|---|---|---|---|---|---|
| B0 | 91.75 | 92.76 | 174.25 | 101.25 | – |
| B1 | 91.75 | 92.77 | 174.25 | 101.25 | – |
| O1 ¹ | 9.45 | 30.48 | 136.75 | 0.01 | – |
| O2 ¹ | 0.01 | 0.00 | 0.01 | 0.01 | – |
| RIGID+B1 | 34.25 | 53.69 | 165.75 | 6.45 | – |
| RIGID+GEO | 24.59 | 45.76 | 160.25 | 6.45 | 31 % / 50 % |

Per pod (median):

| method | Head | Spine | HipsAlt | LeftArm | LeftForeArm | LeftHand | RightArm | RightForeArm | RightHand | LeftUpLeg | LeftLeg | LeftFoot | RightUpLeg | RightLeg | RightFoot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 103.75 | 86.25 | 101.25 | 99.75 | 94.75 | 99.25 | 89.75 | 82.75 | 90.75 | 89.75 | 85.25 | 87.75 | 90.75 | 96.25 | 83.25 |
| RIGID+B1 | 36.25 | 33.25 | 6.45 | 42.25 | 44.25 | 46.75 | 38.25 | 34.25 | 42.25 | 37.75 | 37.25 | 43.75 | 32.75 | 36.25 | 50.25 |
| RIGID+GEO | 25.95 | 21.53 | 6.45 | 25.13 | 34.25 | 33.25 | 28.15 | 26.75 | 27.71 | 25.37 | 29.37 | 33.75 | 21.09 | 21.41 | 33.75 |

### 3.3 Strata (median)

**time since boot (min)**

| since_boot_min | δ B1 | δ GEO-ID | ε RIGID+B1 | ε RIGID+GEO | n (δ B1) |
|---|---|---|---|---|---|
| 0-5 | 9.99 | 9.27 | 26.25 | 24.51 | 7740030 |
| 15-35 | 35.75 | 15.03 | 40.75 | 24.45 | 12831047 |
| 5-15 | 21.65 | 13.59 | 32.75 | 24.79 | 13343951 |

**motion type**

| motion | δ B1 | δ GEO-ID | ε RIGID+B1 | ε RIGID+GEO | n (δ B1) |
|---|---|---|---|---|---|
| bend | 5.89 | 7.91 | 29.11 | 22.49 | 138120 |
| other | 25.89 | 14.43 | 34.75 | 24.55 | 21116325 |
| preparation | 4.07 | 4.07 | 81.75 | 81.75 | 918483 |
| stairs | 10.03 | 6.75 | 115.25 | 113.25 | 51648 |
| still | 21.65 | 12.41 | 31.75 | 23.15 | 9085914 |
| tpose | 20.79 | 11.59 | 42.75 | 28.87 | 1020834 |
| turn | 7.81 | 7.11 | 31.25 | 21.29 | 479434 |
| walk | 7.79 | 8.77 | 22.79 | 18.87 | 1104270 |

**slip**

| slip | δ B1 | δ GEO-ID | ε RIGID+B1 | ε RIGID+GEO | n (δ B1) |
|---|---|---|---|---|---|
| camera_mismatch | 32.25 | 20.81 | 73.75 | 59.75 | 1850406 |
| camera_mismatch+tree_mismatch | 28.45 | 17.75 | 21.77 | 16.07 | 716884 |
| none | 30.25 | 14.55 | 34.25 | 23.71 | 5380924 |
| restarted | 36.25 | 25.63 | 59.25 | 45.25 | 4921543 |
| restarted+camera_mismatch | 20.63 | 12.37 | 25.97 | 18.77 | 1687720 |
| restarted+zero_at_start | 14.21 | 11.61 | 37.75 | 26.77 | 2972771 |
| restarted+zero_at_start+camera_mismatch | 21.13 | 10.99 | 40.75 | 22.63 | 4137963 |
| restarted+zero_at_start+tree_mismatch | 6.47 | 5.51 | 7.99 | 10.47 | 423023 |
| zero_at_start | 15.07 | 9.25 | 19.97 | 14.77 | 5283325 |
| zero_at_start+camera_mismatch | 18.23 | 11.09 | 33.25 | 29.35 | 6529709 |
| zero_at_start+tree_mismatch | 2.33 | 2.33 | 159.75 | 159.75 | 10760 |

**suit version**

| suit | δ B1 | δ GEO-ID | ε RIGID+B1 | ε RIGID+GEO | n (δ B1) |
|---|---|---|---|---|---|
| suit_2026_11_13 | 22.45 | 13.65 | 30.25 | 23.17 | 12042718 |
| suit_2026_11_14 | 22.79 | 12.65 | 37.25 | 25.47 | 21872310 |

**wire mode**

| wire | δ B1 | δ GEO-ID | ε RIGID+B1 | ε RIGID+GEO | n (δ B1) |
|---|---|---|---|---|---|
| binary16 | 22.79 | 12.65 | 37.25 | 25.47 | 21872310 |
| json | 22.45 | 13.65 | 30.25 | 23.17 | 12042718 |

**HipsAlt present**

| hipsalt | δ B1 | δ GEO-ID | ε RIGID+B1 | ε RIGID+GEO | n (δ B1) |
|---|---|---|---|---|---|
| False | 19.99 | 17.55 | 86.25 | 87.25 | 4196566 |
| True | 23.03 | 12.53 | 27.61 | 19.91 | 29718462 |

### 3.4 Paired contrasts over subjects (§8.5)

Each held-out subject's mean error per method; the difference a − b; 10,000 bootstrap resamples of the subjects; Holm across the four contrasts.

| contrast (degrees) | subjects | mean | 95 % interval | p | p (Holm) |
|---|---|---|---|---|---|
| delta: B1 − B0 | 37 | +0.00 | -0.00 – +0.00 | 0.0822 | 0.0822 |
| delta: GEO-ID − B1 | 37 | -10.09 | -13.37 – -6.94 | 0.0001 | 0.0004 |
| eps: RIGID+B1 − B1 | 37 | -38.71 | -51.49 – -26.53 | 0.0001 | 0.0004 |
| eps: RIGID+GEO − RIGID+B1 | 37 | -6.49 | -9.06 – -4.07 | 0.0001 | 0.0004 |

## 4. Through the page (§8.3)

Not run (`--no-page`).

## 5. What no heading correction fixes

A heading correction turns each pod about the vertical. It cannot undo the page's halved root (the hips settle at x* = (100·p + c)/2 because `initialPosition` aliases the hips' own position: a page defect, drawn the same with every method above), nor a mirrored tree map (a reflection is not a rotation about the vertical). Both need the page fixed, not a better estimate. Nor can a correction relative to the phone fix a phone zeroed away from the wearing pose (§4): the phone's Zero sets the drawing's north.

## 6. The retro path's "before" measures (§8.4, on the recordings: descriptive)

Φ3 is the drawn shin's swing direction against the travel (axial, degrees); the truth is OptiTrack's on Nov 13 and absent on Nov 14. These are what a corrected redraw would be measured against; the BVH-to-virtual-pod converter, `twin_v1_bvh` and the before-and-after command (a Should) are not built yet.

| recording | Φ3 left shin | Φ3 right shin | truth left | truth right | Φ7 | root height (cm) |
|---|---|---|---|---|---|---|
| nov13_1341 | -30.51 | 20.58 | 13.91 | -1.87 | -24.82 | 65.83 |
| nov13_1342 | -75.25 | 45.77 | 28.92 | 10.07 | -15.99 | 77.50 |
| nov13_1344 | -61.09 | 49.37 | 10.28 | -0.49 | -10.87 | 82.50 |
| nov13_1347 | -53.66 | 67.28 | 19.16 | -14.59 | -9.35 | 82.00 |
| nov13_1359 | -33.33 | 17.30 | 1.25 | -3.95 | -6.26 | 83.29 |
| nov14 | 71.91 | 8.95 | – | – | 63.67 | 116.40 |
