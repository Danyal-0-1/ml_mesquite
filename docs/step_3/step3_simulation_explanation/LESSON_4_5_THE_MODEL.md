# Lessons 4 and 5, built by you: the model

**This lesson covers two networks:**
- **TCN-P**, the reference network of the Step 3 brief;
- **TCN-EVF**, a network designed for this suit.

It was prepared on 2026-11-25 against `main` at `130e391`, with `twin_v1` on this Mac. It expands Lessons 4 and 5 of
[LEARN_THE_MODEL.md](../LEARN_THE_MODEL.md) in the format you asked for: one function at a time, attempt first, the
front before you write, the back only after you have tried. It follows
[LESSON_2_THE_LOADER.md](LESSON_2_THE_LOADER.md). Your loader's batch, `x` (480, 37, 576), is what both networks eat.

**What is in it.**
- **Two networks.** Both take your loader's `x` (N, 37, T) and return (N, 3, T): cos, sin and log κ. So Lessons 6
  to 8 (the losses, `train`, the wrapper) serve both unchanged.
  - **TCN-P** is the reference TCN of Step 3 brief §7.2, the one the kit's tests pin. You build it first.
  - **TCN-EVF** is a TCN with Equivariant heading evidence and a von Mises Filter. It is designed for this suit,
    phone and data, and it reuses TCN-P as its context network. Section 3 derives it from measurements on `twin_v1`
    and from the literature.
- **Six functions** for `mesqsim/learn/models.py`, in dependency order.
  - Each has the front: the contract, the call graph, the picture, the mathematics with real numbers, notebook
    questions, pseudocode with a shape trace, probes, the signature, and a check script with its exact output.
  - Each also has the back, folded: the answers, a hint ladder, the reference, line by line, and drills.
  - The reference is in the back because your tutoring format asks for it (item 12). It is logged in `WORKLOG.md` as
    an exception to CLAUDE.md rule 14. Open it only after your 15 minutes.

**Where the code goes.** The kit's tests import `mesqsim.learn.models`
([tests/test_model_kit.py:72](../../../tests/test_model_kit.py#L72)). The `models.py` at the repository root is empty,
and no test imports it, so write in `mesqsim/learn/models.py`, next to your `loader.py`.

**A kit bug, fixed today.** The kit's `test_receptive_field_and_causality` failed on a correct TCN, for 20 seeds out of
20. The edge of the receptive field moves step 399 by only about $10^{-8}$, which is below `torch.allclose`'s float32
tolerance. The test now runs in float64 with an absolute tolerance of $10^{-12}$
([tests/test_model_kit.py:85](../../../tests/test_model_kit.py#L85)). It passes for a correct TCN and fails for
look-ahead padding and for a missing dilation (§12).

**Where the numbers come from.** Every number below comes from a command run on this Mac: an Apple M2 Pro, torch
2.14.1, `twin_v1`, and a scratch copy of the code that is not in the repository. Section 12 says how each one was
obtained.

## How to work through this lesson

**The loop for every function:**
```text
read the front ─► notebook questions on paper ─► probes in a REPL ─► write the body (15 min cap)
    ─► run the check script ─► ruff ─► open the back: answers, then hints only if stuck, then compare line by line
```

| step | what | time |
|---|---|---|
| 1 | §1–§3 with a pencil: the picture, the contract, and why TCN-EVF looks the way it does | 45 min |
| 2 | §4.0 skeleton; §4.1 `CausalConv1d` | 30 min |
| 3 | §4.2 `TemporalBlock`; §4.3 `TCN`. The kit's network tests now pass | 50 min |
| 4 | §4.4 `heading_evidence`, the physics layer | 60 min |
| 5 | §4.5 `vm_scan`, the filter | 30 min |
| 6 | §4.6 `TCNEVF` and its equivariance test (§5) | 45 min |
| 7 | Drills (§8), then Lesson 6, the losses | — |

TCN-P alone (steps 2 and 3) is the two-day track. TCN-EVF adds about 2.5 hours, and it is what makes the work yours.

---

## 1. The picture

```text
your loader ─► batch x (N = 15·B, 37, T)    channels: 0-7 x_pod | 8-15 x_phone | 16-21 x_pod_phone | 22-36 one-hot
                 │
                 ├─► TCN-P:   TCN(37) ───────────────────────────────────────────────► (N, 3, T): cos, sin, log κ
                 │
                 └─► TCN-EVF: heading_evidence ─┬─ z: rate, pose-x, pose-y      (N, 3, 2, T), ∝ e^{iε}
                                                └─ context, unchanged by turns   (N, 38, T)
                              context ─► TCN(38 → 7) ─► gains a_k (complex), forgetting λ_t
                              e_t = Σ_k a_k·z_k  ─►  vm_scan: h_t = λ_t h_{t−1} + e_t  ─►  (N, 3, T): Re h, Im h, log κ
                 │
                 ▼
         Lesson 6: cos_loss, von_mises_nll  ─►  Lesson 7: train  ─►  Lesson 8: wrapper ─► score-model
```

## 2. The two networks and their contract

| | TCN-P (reference) | TCN-EVF (designed here) |
|---|---|---|
| input | `x` (N, 37, T) float32, from your `collate` | the same |
| output | (N, 3, T): raw cos, sin, log κ | (N, 3, T): Re h, Im h, log κ (Lesson 6 normalises the first two) |
| causal | yes; receptive field 253 steps (7.9 s) | yes; unbounded memory through the filter |
| a common turn of every pod and the phone | output unchanged (the inputs are) | unchanged |
| one pod turned alone by γ | must be learned (kit test after training) | its ε̂ shifts by exactly −γ, by construction, even untrained |
| parameters | 145,667 | 146,184 (+0.35 %) |
| one batch (480 × 576), forward and backward, on the GPU | 0.219 s | 0.288 s |
| the same on the CPU | 5.55 s | 6.75 s |

**What both must never do.**
- Look ahead: an output at step t uses inputs at or before t only.
- Read a label: no import of `mesqsim.learn.targets`, no `y_*` array (rule 8).
- Assume a north: no input is absolute.

## 3. Designing for Mesquite: from the data to the architecture

### 3.1 What the inputs already guarantee

Every input is unchanged when every pod and the phone turn together (check C5, DATASET_CARD §5.6). So TCN-P cannot
learn north. Its only route to ε is `x_pod_phone`, the pod seen from the phone. With true orientations $R$ and
$\hat R = Y(-\psi)R$, noise aside,

$$M_i \;=\; \hat R_{\mathrm{ph}}^{\mathsf T}\hat R_i \;=\; R_{\mathrm{ph}}^{\mathsf T}\,Y(-\varepsilon_i)\,R_i .$$

So ε sits between two true orientations, and TCN-P must learn to undo the body's own pose to find it. Two facts of the
system show what more a network could use.
- **The pelvis carries two sensors.** HipsAlt and the phone sit on one rigid body, so their angular velocities are
  one rotation seen from two frames. Rotated into one frame, they differ exactly by ε (RIGID,
  [mesqsim/learn/rigid.py](../../../mesqsim/learn/rigid.py)).
- **Bodies have typical poses.** Legs hang down and point forward, and the phone faces the way the hips do. So the
  direction of a pod's axis, seen from the phone, points near a typical azimuth plus ε.

### 3.2 What the data says

**Two parameter-free "evidence" numbers**, computed from the inputs alone (§4.4, no learning). Both are complex
numbers whose phase is ε plus an offset:
- **Rate evidence** $z_{\mathrm{rate}}$: the phone's rate and the pod's rate, both expressed in the phone's frame and
  levelled by its up.
- **Pose evidence** $p_x, p_y$: the pod's x and y axes, seen from the phone and levelled.

**The measurement.** Over all 74 validation sessions we measured each evidence's mean offset $\arg(z) - \varepsilon$
and its resultant length $R$. $R$ runs from 0 (useless) to 1 (a perfectly consistent offset).

| pod | rate, 8 s sums: median error | rate: offset, R | rate while walking: offset, R | pose (pod y): offset, R |
|---|---|---|---|---|
| 2 HipsAlt | 11.24° | −1.2°, 0.73 | −3.4°, **0.95** | −174.4°, 0.61 |
| 1 Spine | 33.89° | 3.0°, 0.42 | −14.1°, 0.48 | 14.0°, 0.56 |
| 9 LeftUpLeg | 106.49° | 137.2°, 0.15 | **−180.0°**, 0.46 | 9.1°, 0.60 |
| 10 LeftLeg | 71.09° | −9.9°, 0.13 | 7.6°, 0.53 | 16.4°, **0.58** |
| 11 LeftFoot | 75.08° | 30.1°, 0.14 | 32.2°, **0.74** | 174.3°, 0.38 |
| 6 RightArm | 45.23° | −9.3°, 0.39 | −36.3°, 0.61 | −106.5°, 0.57 |

**What the table says.**
- **For the rigid pair the physics works as it stands.** HipsAlt's rate evidence, summed over 8 s, gives ε with a
  median error of 11.24°, unbiased. While walking its offset is −3.4° with R = 0.95.
- **For a limb the rate evidence is offset, consistently within a motion.** The thigh's is flipped by 180° while
  walking. That is why its median error is 106°, worse than chance: the offset depends on the motion. So the network
  must learn a phase correction that depends on context.
- **Pose evidence is informative but offset.** For the shin the offset is 16.4° with R = 0.58. HipsAlt's −174° is the
  back-versus-front mounting: HipsAlt sits on the lower back, the phone on the front of the belt.

**At one step.** At step 26,013 of `val_KIT_12_v0`, the worked step of Lesson 1:
- the shin's ε is 172.501°, and its pose-y evidence lies 7.10° from it, while its rate evidence lies 124.86° away;
- HipsAlt's rate evidence lies 1.57° from its ε of 58.882°.

Neither evidence is enough alone. A network has to choose between them, rotate them and remember them.

### 3.3 Five requirements, five design answers

| the system's requirement | what TCN-EVF does | borrowed from |
|---|---|---|
| R1. ε lives only in the phone-relative geometry | compute heading evidence explicitly, as complex numbers ∝ $e^{i\varepsilon}$ (§4.4) | RIGID's closed form (Step 2's hinge closed form, [MATH_EXPLAINED.md §6.2](../../explain/MATH_EXPLAINED.md)); the heading-agnostic frame of RoNIN (Herath et al. 2020) |
| R2. turning one pod must turn its answer, and nothing else | keep the evidence's phase, and weight it only by complex gains computed from inputs that no turn changes | rotation as a phase in harmonic networks (Worrall et al. 2017); equivariant and steerable CNNs (Cohen & Welling 2016; Weiler & Cesa 2019) |
| R3. the offset depends on the motion (§3.2) | an invariant context network, TCN-P's body on 38 invariant channels, outputs the gains, so it can rotate a thigh's evidence by 180° while walking | Bai et al. 2018; He et al. 2016 |
| R4. drift is slow, evidence comes in bursts, a restart or a relocalisation resets ε | a learned von Mises filter: the resultant $h_t = \lambda_t h_{t-1} + e_t$ remembers beyond 7.9 s, and $\lambda_t$ drops when the context sees a gap or a restart | Step 2's von Mises filter; circular filtering (Kurz et al. 2016); learned filters (Haarnoja et al. 2016; TLIO, Liu et al. 2020); selective linear recurrences (Orvieto et al. 2023; Gu & Dao 2023) |
| R5. κ must mean something | κ̂ = s·\|h\|: consistent evidence builds a long resultant, and inconsistent evidence cancels | the mean resultant length (Mardia & Jupp 2000); von Mises outputs (Prokudin et al. 2018) |

### 3.4 TCN-EVF, end to end

**Notation.** For each sequence (one pod $i$ of one window) and step $t$:
- $g$ is the phone's up, $u$ the phone's rate and $\omega$ the pod's rate (in its own frame);
- $c_1, c_2$ are the columns of $M_i$, and $c_3 = c_1 \times c_2$;
- $\perp(a) = a - (a\cdot g)\,g$ removes the vertical part.

$$v = M_i\,\omega = c_1\omega_x + c_2\omega_y + c_3\omega_z \qquad\text{(the pod's rate, seen from the phone)}$$

$$z_{\mathrm{rate}} = \perp u \cdot \perp v \;+\; i\, g\cdot(\perp v \times \perp u)$$

$$r_1 = \perp e_x,\quad r_2 = g\times r_1,\qquad p_k = \overline{\big(\perp c_k\cdot r_1 + i\,\perp c_k\cdot r_2\big)},\quad k = x, y$$

**The context** has 38 channels, all unchanged by any heading turn:
- `x_pod` (8) and `x_phone` (8);
- the one-hot (15);
- $\log(1 + |z|)$ for each of the three evidences (3);
- the cross terms $z_{\mathrm{rate}}\,\bar p_k / (|z_{\mathrm{rate}}||p_k|)$, 2 complex = 4 channels.

**Its network.** The context goes through $\mathrm{TCN}(38 \to 7)$, which outputs three complex gains $a_k$ and a
forgetting logit $d$:

$$\lambda_t = e^{-\operatorname{softplus}(d_t)} \in (0, 1),\qquad
e_t = \sum_k a_k(t)\,\frac{z_k(t)}{1 + |z_k(t)|},\qquad
h_t = \lambda_t\,h_{t-1} + e_t,\quad h_{-1} = 0$$

**The output:**

$$\hat\varepsilon_t = \arg h_t,\qquad \log\hat\kappa_t = \operatorname{clamp}\!\big(\log s + \log|h_t|,\,-5,\,12\big),$$

returned as $(\mathrm{Re}\,h, \mathrm{Im}\,h, \log\hat\kappa)$, where $s = e^{\texttt{log\_scale}}$ is one learned
scalar.

**Why the filter is a von Mises filter.** Write a von Mises belief as its natural parameter, $\kappa e^{i\mu}$.
- The product of two beliefs adds their natural parameters ([MATH_EXPLAINED.md §9.2](../../explain/MATH_EXPLAINED.md)),
  so $+\,e_t$ is the exact update with the evidence $e_t$.
- Prediction keeps the mean and shrinks the resultant, $A(\kappa') = A(\kappa)e^{-q\Delta t/2}$ (§9.3). Our
  $\lambda_t$ is the learned, state-independent version of that shrink: exact for weak beliefs, an approximation for
  strong ones.
- That approximation is what makes the recursion linear, hence stable and parallelisable over time (Martin & Cundy
  2018; Orvieto et al. 2023).
- The forgetting is *selective*: $\lambda_t$ depends on the input, as in Mamba (Gu & Dao 2023). The context sees a
  pod's age and held flag, so it can forget after a restart.

### 3.5 The three guarantees, proved

1. **Causal.** The context network is causal (the TCN), the evidence uses step $t$ only, and $h_t$ uses $e_{\le t}$.
2. **Blind to a common turn.** Every input is unchanged (C5), so every output is.
3. **Exactly equivariant to one pod's turn.** Turning pod $i$'s reports by $Y(\gamma)$ maps
   $M_i \mapsto \mathrm{Rot}_g(\gamma)M_i$, because $\hat R_{\mathrm{ph}}^{\mathsf T}Y(\gamma)\hat R_{\mathrm{ph}}$ is the
   turn by γ about $g = \hat R_{\mathrm{ph}}^{\mathsf T}e_z$. It leaves `x_pod` and `x_phone` unchanged.
   - Then $\perp v$ and $\perp c_k$ turn by γ about $g$, so $z_{\mathrm{rate}}$ and every $p_k$ are multiplied by
     $e^{-i\gamma}$.
   - Every context channel is unchanged: the magnitudes, and the cross terms whose phases cancel. So the gains and λ
     are unchanged.
   - Therefore $e_t$ and $h_t$ are multiplied by $e^{-i\gamma}$: $\hat\varepsilon \mapsto \hat\varepsilon - \gamma$
     and $\hat\kappa$ is unchanged, exactly as $\varepsilon_i \mapsto \varepsilon_i - \gamma$.
   - With random weights, the measured shift is −30.000° for γ = 30°. Over γ = 30°, 90° and 180° the worst deviation
     is $1.8\cdot10^{-4}$° (float32 rounding). An untrained TCN-EVF passes the kit's turned-pod test, which the brief
     wrote for a *trained* TCN-P.

### 3.6 What is borrowed, and what is new

- **Borrowed.**
  - Dilated causal residual convolutions (van den Oord et al. 2016; Bai et al. 2018; He et al. 2016).
  - Rotation as a complex phase, with norm nonlinearities (Worrall et al. 2017).
  - Learned filters with a network's measurements and uncertainty (Haarnoja et al. 2016; Liu et al. 2020).
  - Gated linear recurrences (Orvieto et al. 2023; Gu & Dao 2023).
  - Von Mises outputs (Prokudin et al. 2018).
- **New here, as far as this project's reading list goes:**
  - turning the suit's own structure into the network's symmetry: the phone anchor, the rigid pelvis pair, and
    turns of one pod;
  - two physics evidences, rate and pose, built from the stored features without parameters;
  - a von Mises filter in natural-parameter form whose evidence weights and forgetting come from an invariant TCN.

  Together these make the turned-pod property a theorem instead of a training target.

### 3.7 What it does not claim yet

None of this says TCN-EVF beats TCN-P. Both fit one real batch: after 300 Adam steps, TCN-P reaches a median error of
0.84° and TCN-EVF 1.80°, on 60 sequences. That checks the plumbing, not the generalisation. The claim to test, on the
validation split with `score-model` (§8), is this:
- equivariance by construction,
- plus memory beyond the receptive field,
- plus context-dependent gains,

should generalise better, especially at the far end of the body (H7) and after slips.

### 3.8 The same design in the language of sensor fusion (Mitchell 2007)

**The book.** H. B. Mitchell, *Multi-Sensor Data Fusion: An Introduction* (Springer, 2007), is the textbook frame for
what TCN-EVF does: align every source into one frame, turn each into evidence, combine, and filter over time.
- Read the chapters next to the parts of this lesson they explain.
- They are cited by title and first page, the parts of the 2007 contents I could check (§12). Look up the chapter and
  section numbers in your copy.
- The third column says what to look for in each chapter. It is not a summary of the chapter.

| this lesson | Mitchell 2007 | read it for |
|---|---|---|
| §3.1 (the measurement model), §3.2 (each evidence's error) | *Sensors*, p. 15 | a sensor as a model: what it measures, and with what error |
| §1: TCN-P fuses raw inputs in one network; TCN-EVF extracts evidence first, then fuses | *Architecture*, p. 29 | where in a pipeline fusion happens, and what each choice costs |
| §3.1: the phone's frame is the one frame the whole suit shares | *Common Representational Format*, p. 47 | why sources must share one format before they can be fused |
| §3.4, §4.4: $M_i$, and ε as the turn that puts pod i into the phone's frame | *Spatial Alignment*, p. 69 | ε *is* a spatial-alignment parameter: it registers pod i onto the phone |
| the age and held channels; the common clock (Step 2 brief §5.3) | *Temporal Alignment*, p. 83 | sources sampled at different times and rates: pods on a 32 Hz grid, phone messages when they arrive |
| the context's $\log(1+\lvert z\rvert)$: magnitudes from 0 to large, on one scale | *Sensor Value Normalization*, p. 97 | bringing sources of different scales onto one scale |
| §3.4: evidence adds in natural parameters | *Bayesian Inference*, p. 115 | how independent measurements combine into one posterior |
| Lesson 6: the von Mises likelihood | *Parameter Estimation*, p. 133 | estimating parameters from a likelihood |
| §4.6: the norm nonlinearity $z/(1+\lvert z\rvert)$ caps what any one evidence can contribute | *Robust Statistics*, p. 155 | bounding the influence of an outlier |
| §4.5: `vm_scan`, a predict step (λ) and an update step (+e) | *Sequential Bayesian Inference*, p. 173 | the recursive predict–update cycle, and the Kalman filter |
| §8: when to trust an estimate (H5); Step 4 | *Bayesian Decision Theory*, p. 201 | deciding with a calibrated posterior |
| §3.4: $\sum_k a_k z_k$; Step 4's fusion of geometry and learning | *Ensemble Learning*, p. 221 | combining several estimators with weights |

**The bridge: Gaussian fusion and von Mises fusion.**
- **The Gaussian rule.** Two independent estimates $\mu_1, \mu_2$ with variances $\sigma_1^2, \sigma_2^2$ fuse into
  the inverse-variance mean, and their precisions add:

  $$\hat\mu = \frac{\mu_1/\sigma_1^2 + \mu_2/\sigma_2^2}{1/\sigma_1^2 + 1/\sigma_2^2},\qquad
  \frac{1}{\hat\sigma^2} = \frac{1}{\sigma_1^2} + \frac{1}{\sigma_2^2}.$$

  In information form this is pure addition, which is what the information filter does.
- **The von Mises rule.** Two beliefs combine as $\kappa_1e^{i\mu_1} + \kappa_2e^{i\mu_2}$ (§3.4).
- **Confident and close, the two rules agree.** With $\sigma^2 \approx 1/\kappa$, write $e^{i\mu_k} \approx
  e^{i\bar\mu}\big(1 + i(\mu_k - \bar\mu)\big)$. Then the sum is
  $(\kappa_1+\kappa_2)\,e^{i\bar\mu}\big(1 + i\sum_k\kappa_k(\mu_k-\bar\mu)/(\kappa_1+\kappa_2)\big)$: its phase is
  the inverse-variance mean, and its length is the sum of the precisions.
  - Worked: κ = 100 at 10° and κ = 300 at 14°. The Gaussian rule gives 13.0000° with precision 400; the von Mises sum
    gives 13.0003° with $\lvert h\rvert$ = 399.82.
- **Across the wrap, only the circular rule works.** For 170° and −170° with equal weight, the Gaussian rule on raw
  angles gives 0.0°; the von Mises sum gives 180.0° ($\lvert h\rvert$ = 1.9696). That is why $h$ is a sum of complex
  numbers, never an average of angles (Beyer et al. 2015).
- **Prediction is where the lesson's filter departs from a Kalman filter.**
  - Gaussian prediction adds the process variance, $\sigma'^2 = \sigma^2 + q\Delta t$, so
    $\kappa' \approx 1/(1/\kappa + q\Delta t)$ for large κ (MATH_EXPLAINED §9.3).
  - The lesson's λ multiplies instead, $\kappa' = \lambda\kappa$. At λ = 0.99005 ($q\Delta t$ = 0.0200), reading
    $\lvert h\rvert$ as κ:

    | κ | 0.5 | 10 | 1000 |
    |---|---|---|---|
    | λκ (the lesson) | 0.495 | 9.900 | 990.050 |
    | $1/(1/\kappa + q\Delta t)$ (Gaussian) | 0.495 | 8.333 | 47.619 |

  - So a fixed λ forgets a confident belief far more slowly than drift erodes it. The learned $\lambda_t$ has to lower
    itself for that, and §4.5's drill 3 asks what exact prediction would cost. This is the price of the linear
    recursion of §3.4.

---

## 4. The build, function by function

**Study first, for all of §4:**
- Karpathy, *Building makemore Part 5: Building a WaveNet* (video, 2022);
- DLS Course 4, weeks 1 and 2: padding, 1×1 convolutions, ResNets;
- Bai et al. 2018, §3;
- PyTorch's *Build the Neural Network* tutorial.

Full references are in §11.

### 4.0 The module's skeleton

Type this first. Every function raises until you write it, so the kit's network tests turn from "skipped" to
"failed", and they turn green one by one.

```python
"""TCN-P and TCN-EVF (docs/step_3/step3_simulation_explanation/LESSON_4_5_THE_MODEL.md).

* :class:`TCN`: the reference temporal convolutional network of Step 3 brief §7.2, (N, C_in, T) -> (N, out, T).
* :class:`TCNEVF`: TCN with equivariant heading evidence and a von Mises filter, (N, 37, T) -> (N, 3, T).
Both are causal; neither reads a label (CLAUDE.md rule 8).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["LOG_KAPPA_RANGE", "N_EVIDENCE", "N_CONTEXT", "CausalConv1d", "TemporalBlock", "TCN", "cmul", "conj",
           "Evidence", "heading_evidence", "vm_scan", "TCNEVF"]

LOG_KAPPA_RANGE = (-5.0, 12.0)
"""Clamp of log kappa: kappa from 0.0067 to 1.6e5 (assumption)."""
N_EVIDENCE = 3   # rate, pose (pod x axis), pose (pod y axis)
N_CONTEXT = 38   # x_pod 8, x_phone 8, one-hot 15, log1p |evidence| 3, rate-pose cross terms 2 x 2
```

---

### 4.1 `CausalConv1d`: a convolution that never looks ahead

**1. What it must do.** It takes `x` (N, C_in, T) float32 and returns (N, C_out, T): the same T, with no look-ahead.
Output step t may depend on input steps t − (k − 1)·d … t only. It holds `kernel_size·C_in·C_out + C_out` parameters,
in one `nn.Conv1d`.

**2. Where it sits.**
`TemporalBlock.forward → CausalConv1d.forward → F.pad → nn.Conv1d`.

**3. The mental image.** A comb with k teeth, d steps apart, slides along the time line. Before each read you glue
(k − 1)·d blank steps to the *left* end, so the comb's last tooth always sits on "now".

**4. The mathematics.** PyTorch computes a cross-correlation: $y_t = b + \sum_{j=0}^{k-1} w_j\,x^{\mathrm{pad}}_{t + jd}$.
With left padding $P = (k-1)d$, $x^{\mathrm{pad}}_s = x_{s-P}$, so

$$y_t = b + \sum_{j=0}^{k-1} w_j\,x_{t-(k-1-j)d}.$$

The taps are $t, t-d, \dots, t-(k-1)d$ and nothing later. The output length is $T + P - (k-1)d = T$.
- **The impulse example.** With $w = [1, 2, 3]$, $d = 2$ and $x = [1, 0, 0, 0, 0, 0, 0]$, the output is
  $y = [3, 0, 2, 0, 1, 0, 0]$. Reading it: $y_0 = w_2x_0$, $y_2 = w_1x_0$, $y_4 = w_0x_0$.
- **The largest pad in the network** is $(3 - 1)\cdot 32 = 64$ steps.

**5. Notebook questions.**
1. With k = 3, d = 8 and T = 576: how long is the padded input, and how long the output?
2. Write $y_t$ for k = 3, d = 2 as a sum over x.
3. What does symmetric padding of 1 do to an impulse at t = 3, for k = 3, d = 1?
4. How many parameters does `CausalConv1d(37, 64, 3)` hold?

**6. Pseudocode, with a shape trace** for `CausalConv1d(37, 64, 3, 32)` on (2, 37, 576):
```text
__init__(c_in, c_out, k, d):
1  left ← (k − 1)·d                                     # 64
2  conv ← Conv1d(c_in, c_out, k, dilation = d)          # weight (64, 37, 3), bias (64,)
forward(x):                                             # x (2, 37, 576)
3  xp ← x padded with `left` zeros on the left of time  # (2, 37, 640)
4  return conv(xp)                                      # (2, 64, 640 − 64) = (2, 64, 576)
```

**7. Probes.**
```python
>>> import torch, torch.nn.functional as F; from torch import nn
>>> F.pad(torch.arange(5.).view(1, 1, 5), (2, 0)).tolist()    # (left, right) pads the LAST axis
[[[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]]]
>>> nn.Conv1d(1, 1, 3, dilation=2)(torch.zeros(1, 1, 7)).shape  # no padding: T - (k-1)d
torch.Size([1, 1, 3])
>>> c = nn.Conv1d(37, 64, 3); tuple(c.weight.shape), tuple(c.bias.shape)
((64, 37, 3), (64,))
>>> s = nn.Conv1d(1, 1, 3, padding="same", bias=False)          # weight set to [1, 2, 3], impulse at t = 3
>>> s(impulse).flatten().tolist()                                # output at t = 2 already sees x[3]
[0.0, 0.0, 3.0, 2.0, 1.0, 0.0, 0.0]
>>> c(torch.zeros(37, 576)).shape                                # an UNBATCHED input is accepted, silently
torch.Size([64, 574])
```

**8. Write it** (15 minutes):
```python
class CausalConv1d(nn.Module):
    """A 1-D convolution that never looks ahead: (N, C_in, T) -> (N, C_out, T), left padding (k - 1) * d."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int = 1) -> None: ...

    def forward(self, x: Tensor) -> Tensor: ...
```

**9. Check.** Save this as `check_causal_conv.py` at the repository root and run `python check_causal_conv.py`:
```python
"""Lesson 4-5, function 1: CausalConv1d. Run from the repository root: python check_causal_conv.py"""
import torch
from mesqsim.learn.models import CausalConv1d

conv = CausalConv1d(1, 1, kernel_size=3, dilation=2)
with torch.no_grad():
    conv.conv.weight.copy_(torch.tensor([[[1.0, 2.0, 3.0]]]))
    conv.conv.bias.zero_()
print(conv(torch.tensor([[[1.0, 0, 0, 0, 0, 0, 0]]])).flatten().tolist())   # 1: the taps come out reversed
print(conv.left, tuple(CausalConv1d(37, 64, 3, 32)(torch.zeros(2, 37, 576)).shape))  # 2: the pad; length kept
torch.manual_seed(0)
c = CausalConv1d(4, 4, 3, 8)
x = torch.randn(1, 4, 100)
x2 = x.clone()
x2[..., 60:] = torch.randn(1, 4, 40)
print(torch.equal(c(x)[..., :60], c(x2)[..., :60]))                       # 3: nothing before 60 sees 60 on
```

Expected output:
```text
[3.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0]
4 (2, 64, 576)
True
```

What each line proves:
1. the taps and their order;
2. the pad size, and that T is kept at the largest dilation;
3. causality, exactly: bitwise equal.

Then run `python -m ruff check mesqsim/learn/models.py`.

<details>
<summary><b>THE BACK</b>: open only after you have tried</summary>

**10. Answers.**
1. 576 + 16 = 592 steps padded; 592 − 16 = 576 out.
2. $y_t = b + w_0x_{t-4} + w_1x_{t-2} + w_2x_t$.
3. The output at t = 2 becomes $w_2x_3$: it sees the future, as probe 4 shows.
4. 37·64·3 + 64 = 7,168.

**11. Hints.**
1. Store the pad in `__init__`; `forward` is one line.
2. `F.pad(x, (left, 0))` pads the last axis, which is time.
3. `self.conv(F.pad(x, (self.left, 0)))`.

**12. Reference.**
```python
class CausalConv1d(nn.Module):
    """A 1-D convolution that never looks ahead: (N, C_in, T) -> (N, C_out, T), left padding (k - 1) * d."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, dilation=dilation)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (self.left, 0)))
```

**13. Line by line.**

| line | syntax and why | the pitfall, and its real error |
|---|---|---|
| `class CausalConv1d(nn.Module)` | a module, so its `Conv1d` is registered: `.parameters()`, `.to(device)` and `state_dict` see it | a plain class: the optimiser never sees the weights |
| `super().__init__()` | must come before assigning submodules; it builds the registries | omit it: `AttributeError: cannot assign module before Module.__init__() call` |
| `self.left = (kernel_size - 1) * dilation` | computed once; an int, not a tensor, so it is not a parameter | `kernel_size - 1` alone: lengths shrink, and the block's add fails with `The size of tensor a (576) must match the size of tensor b (574) at non-singleton dimension 2` |
| `nn.Conv1d(..., dilation=dilation)` | no `padding=` argument: we pad by hand, on one side | `padding="same"` looks ahead (probe 4); the fixed kit test fails |
| `F.pad(x, (self.left, 0))` | `(left, right)` for the last axis. Functional, so there is no state | a (37, 576) unbatched input is silently accepted (probe 5): always pass (N, C, T) |
| style | PEP 8 names; the docstring states shapes, as the repository does | float64 input with float32 weights: `RuntimeError: Input type (double) and bias type (float) should be the same` |

**14. Master it.**
1. Add `padding_mode` support for `"replicate"` (`F.pad(..., mode="replicate")`), and explain why zero padding is
   right here: there is no data before the window, and the loss ignores the warm-up anyway.
2. Write a test that the impulse response of `CausalConv1d(1, 1, 3, d)` is non-zero only at 0, d and 2d, for
   d = 1, 2, 4.

Next: two of these make a block.
</details>

---

### 4.2 `TemporalBlock`: two causal convolutions and a shortcut

**1. What it must do.** It takes (N, C_in, T) and returns (N, C_out, T) ≥ 0. It holds two `CausalConv1d`s with ReLUs,
and a shortcut that is a 1×1 convolution when C_in ≠ C_out and the identity otherwise. Its receptive field is
1 + 2(k − 1)d.

**2. Where it sits.**
`TCN.forward → TemporalBlock.forward → CausalConv1d ×2, the shortcut, F.relu`.

**3. The mental image.** A main road with two filters on it, and a bypass. The block only has to learn the *change*
to its input. That is why deep stacks still train (He et al. 2016).

**4. The mathematics.**

$$y = \mathrm{ReLU}\big(\mathrm{conv}_2(\mathrm{ReLU}(\mathrm{conv}_1(x))) + S x\big),$$

where $S$ is the 1×1 shortcut or $I$.
- **Its receptive field.** Each convolution adds $(k-1)d$ steps of memory, so one block adds $2(k-1)d$. For d = 1
  that is 5 steps in all.
- **Its parameters:**
  - 37 → 64: $(37\cdot64\cdot3 + 64) + (64\cdot64\cdot3 + 64) + (37\cdot64 + 64) = 7{,}168 + 12{,}352 + 2{,}432 = 21{,}952$;
  - 64 → 64: $2\cdot 12{,}352 = 24{,}704$, because the identity shortcut has none.
- **No normalisation layer.** The brief's counts leave no room for one. BatchNorm would also mix steps inside a
  window during training, the future included (Ioffe & Szegedy 2015).

**5. Notebook questions.**
1. Why does only the first block need a 1×1 shortcut?
2. What range do the block's outputs take?
3. Count the parameters for 25 → 64.
4. Why does the shortcut not change causality?

**6. Pseudocode, with a shape trace** for (2, 37, 576), 37 → 64, d = 4:
```text
1  y ← relu(conv1(x))          # (2, 64, 576)
2  y ← relu(conv2(y))          # (2, 64, 576)
3  s ← skip(x)                 # 1×1: (2, 64, 576); identity when the widths match
4  return relu(y + s)          # (2, 64, 576), every value ≥ 0
```

**7. Probes.**
```python
>>> torch.zeros(2, 64, 576) + torch.zeros(2, 37, 576)        # forgot the 1×1 shortcut
RuntimeError: The size of tensor a (64) must match the size of tensor b (37) at non-singleton dimension 1
>>> x = torch.randn(2, 64, 5); nn.Identity()(x) is x            # free: no copy, no parameters
True
>>> sum(p.numel() for p in nn.Conv1d(37, 64, 1).parameters())
2432
>>> F.relu(torch.tensor([-1., 0., 2.])).tolist()
[0.0, 0.0, 2.0]
```

**8. Write it:**
```python
class TemporalBlock(nn.Module):
    """Two causal convolutions with ReLUs and a residual shortcut, 1x1 when the width changes."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int) -> None: ...

    def forward(self, x: Tensor) -> Tensor: ...
```

**9. Check** (`check_block.py`):
```python
"""Function 2: TemporalBlock."""
import torch
from mesqsim.learn.models import TemporalBlock


def n(m):
    return sum(p.numel() for p in m.parameters())


print(n(TemporalBlock(37, 64, 3, 1)), n(TemporalBlock(64, 64, 3, 2)))      # 1: 1x1 shortcut only when widths differ
b = TemporalBlock(37, 64, 3, 4)
print(tuple(b(torch.zeros(2, 37, 576)).shape), type(TemporalBlock(64, 64, 3, 2).skip).__name__)   # 2
torch.manual_seed(0)
x = torch.randn(1, 37, 200)
x2 = x.clone()
x2[..., 150:] += 1.0
print(torch.equal(b(x)[..., :150], b(x2)[..., :150]), bool((b(x) >= 0).all()))  # 3: causal; ReLU output
```

Expected:
```text
21952 24704
(2, 64, 576) Identity
True True
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. Only there do the widths differ (37 or 25 → 64), and an addition needs equal channels.
2. $[0, \infty)$, because of the last ReLU.
3. $(25\cdot64\cdot3 + 64) + 12{,}352 + (25\cdot64 + 64) = 4{,}864 + 12{,}352 + 1{,}664 = 18{,}880$.
4. A 1×1 convolution reads step t only.

**11. Hints.**
1. Three submodules: `conv1`, `conv2`, `skip`.
2. `nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()`.
3. `return F.relu(y + self.skip(x))`.

**12. Reference.**
```python
class TemporalBlock(nn.Module):
    """Two causal convolutions with ReLUs and a residual shortcut, 1x1 when the width changes."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(c_in, c_out, kernel_size, dilation)
        self.conv2 = CausalConv1d(c_out, c_out, kernel_size, dilation)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        y = F.relu(self.conv1(x))
        y = F.relu(self.conv2(y))
        return F.relu(y + self.skip(x))
```

**13. Line by line.**

| line | syntax and why | the pitfall |
|---|---|---|
| `self.skip = ... if ... else nn.Identity()` | a conditional expression keeps one name for both cases, so `forward` has no branch | `self.skip = None`, then `if self.skip:` in `forward`: a branch on every call, and `state_dict` keys that depend on the widths |
| `F.relu` rather than `nn.ReLU()` modules | it has no parameters and no state, so the functional form is clearer. Bai et al. use modules; both are fine | `inplace=True` ReLUs on a tensor needed by autograd can break the backward pass |
| ReLU *after* the add | as in Bai et al. 2018 and He et al. 2016; the brief's counts do not depend on it | dropping the last ReLU changes nothing in the counts, but changes the function. Keep the reference |
| no BatchNorm or LayerNorm | the counts 142,595 and 145,667 forbid any parameters there; BatchNorm also reads future steps of a training window | weight norm (Salimans & Kingma 2016), as in Bai et al., adds parameters and breaks the count test |

**14. Master it.**
1. Add `dropout: float = 0.0` (`F.dropout(y, self.dropout, self.training)`) after each ReLU, and show that the
   parameter count is unchanged.
2. Prove on paper that the block's receptive field is $1 + 2(k-1)d$. Check it with autograd: which input steps have a
   non-zero gradient at the last output step?

Next: six blocks and a head make the TCN.
</details>

---

### 4.3 `TCN`: the reference network (Lesson 5)

**1. What it must do.** `TCN(in_features, channels=64, kernel_size=3, dilations=(1, 2, 4, 8, 16, 32), out_features=3)`
maps (N, in_features, T) to (N, out_features, T). It holds exactly 142,595 parameters for 25 inputs and 145,667 for
37. It exposes `receptive_field = 253`. The kit calls it with exactly these keywords
([tests/test_model_kit.py:72](../../../tests/test_model_kit.py#L72)).

**2. Where it sits.**
`your wrapper, train → TCN.forward → TemporalBlock ×6 → head (1×1 Conv1d)`. TCN-EVF reuses it as its context network.

**3. The mental image.** A stack of combs whose teeth spread twice as far at every level: each output step can see
253 steps (7.9 s) back, with only 12 convolutions.

**4. The mathematics.**
- **The receptive field:** $1 + \sum_{\text{blocks}} 2(k-1)d = 1 + 4\cdot(1+2+4+8+16+32) = 253$.
- **The parameters for TCN-P:** block 1, 21,952; blocks 2–6, $5\cdot 24{,}704 = 123{,}520$; the head,
  $64\cdot3 + 3 = 195$; in all, **145,667**. For TCN-J: 18,880 + 123,520 + 195 = **142,595**.
- **Why the kit's receptive-field test needed float64.** The edge of the receptive field acts through the outermost
  tap of all 12 convolutions. With PyTorch's default initialisation (Kaiming-uniform; He et al. 2015) each weight is
  of order $1/\sqrt{\text{fan-in}}$. The product of 12 such factors moves step 399 by about $10^{-8}$: measured
  $|\partial y_{399}/\partial x_{147}|$ is between $7.8\cdot10^{-9}$ and $1.6\cdot10^{-8}$ over four seeds. That is
  below float32 `allclose`'s tolerance, but clearly non-zero in float64.

**5. Notebook questions.**
1. Derive 253 from the comb picture.
2. Count TCN-J's 142,595.
3. What is the output shape for `x` (480, 37, 576)?
4. What would `dilations=(1, 2, 4, 8, 16)` give for the receptive field?

**6. Pseudocode** for `TCN(37)` on (480, 37, 576):
```text
__init__:
1  widths ← [in_features] + [channels] × len(dilations)          # [37, 64, 64, 64, 64, 64, 64]
2  blocks ← ModuleList(TemporalBlock(w_in, w_out, k, d) for consecutive widths, dilations)
3  head   ← Conv1d(channels, out_features, 1)
4  receptive_field ← 1 + Σ 2(k − 1)d                             # 253
forward(x):                                                       # (480, 37, 576)
5  for each block: x ← block(x)                                  # (480, 64, 576)
6  return head(x)                                                # (480, 3, 576)
```

**7. Probes.**
```python
>>> class Bad(nn.Module):                       # blocks in a plain list are invisible to .parameters()
...     def __init__(self):
...         super().__init__(); self.blocks = [nn.Conv1d(37, 64, 3) for _ in range(6)]; self.head = nn.Conv1d(64, 3, 1)
>>> sum(p.numel() for p in Bad().parameters())
195
>>> list(zip([37] + [64] * 6, (1, 2, 4, 8, 16), strict=True))
ValueError: zip() argument 2 is shorter than argument 1
>>> [37, *[64] * 6]
[37, 64, 64, 64, 64, 64, 64]
>>> 1 + sum(2 * (3 - 1) * d for d in (1, 2, 4, 8, 16, 32))
253
```

**8. Write it:**
```python
class TCN(nn.Module):
    """The reference TCN of Step 3 brief §7.2: (N, C_in, T) -> (N, out_features, T), causal."""

    def __init__(self, in_features: int, channels: int = 64, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32), out_features: int = 3) -> None: ...

    def forward(self, x: Tensor) -> Tensor: ...
```

**9. Check** (`check_tcn.py`), then the kit's tests:
```python
"""Function 3: TCN, the reference of Step 3 brief §7.2."""
import torch
from mesqsim.learn.models import TCN


def n(m):
    return sum(p.numel() for p in m.parameters())


print(n(TCN(25)), n(TCN(37)), TCN(37).receptive_field)                    # 1: the brief's counts, 253
print(tuple(TCN(37)(torch.zeros(2, 37, 576)).shape), len(TCN(37).blocks))  # 2: (N, 3, T); six blocks
net = TCN(25).double().eval()
x = torch.randn(1, 25, 600, dtype=torch.float64, requires_grad=True)
g = torch.autograd.grad(net(x)[0, :, 399].sum(), x)[0][0]
print(int((g.abs().sum(0) > 0).nonzero().min()))                         # 3: the earliest step that reaches 399
```

Expected:
```text
142595 145667 253
(2, 3, 576) 6
147
```

Line 3 proves the receptive field structurally: 399 − 252 = 147. Then:
```bash
MESQ_DATA_DIR=../mesquite_work/data MESQ_OUTPUT_DIR=../mesquite_work/outputs \
  python -m pytest -q tests/test_model_kit.py -k "parameter_counts or receptive or common_turn"
```
Expect `3 passed` (the common-turn test needs AMASS; it passes by itself, because the inputs are blind).

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. 253: block 1 sees 5 steps, and each later block adds 4d.
2. 4,864 + 12,352 + 1,664 + 123,520 + 195 = 142,595.
3. (480, 3, 576).
4. 1 + 4·31 = 125.

**11. Hints.**
1. The widths list pairs each block's input and output.
2. `nn.ModuleList(TemporalBlock(a, b, kernel_size, d) for a, b, d in zip(widths[:-1], widths[1:], dilations,
   strict=True))`.
3. Store `receptive_field` as a plain int attribute.

**12. Reference.**
```python
class TCN(nn.Module):
    """The reference TCN of Step 3 brief §7.2: (N, C_in, T) -> (N, out_features, T), causal."""

    def __init__(self, in_features: int, channels: int = 64, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32), out_features: int = 3) -> None:
        super().__init__()
        widths = [in_features, *[channels] * len(dilations)]
        self.blocks = nn.ModuleList(TemporalBlock(a, b, kernel_size, d)
                                    for a, b, d in zip(widths[:-1], widths[1:], dilations, strict=True))
        self.head = nn.Conv1d(channels, out_features, 1)
        self.receptive_field = 1 + sum(2 * (kernel_size - 1) * d for d in dilations)

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return self.head(x)
```

**13. Line by line.**

| line | syntax and why | the pitfall |
|---|---|---|
| `dilations: tuple[int, ...] = (1, 2, ...)` | an immutable default, so it is safe as a default argument (Fluent Python, ch. 6) | a list default is shared between calls |
| `widths = [in_features, *[channels] * len(dilations)]` | unpacking builds the list in one expression | off by one: 6 widths for 6 blocks. `zip(..., strict=True)` turns that into `ValueError: zip() argument 2 is shorter than argument 1` |
| `nn.ModuleList(...)` | registers every block (probe 1) | a plain list: 195 parameters, and the count test fails |
| `zip(widths[:-1], widths[1:], dilations, strict=True)` | consecutive pairs; `strict` (Python 3.10) catches mismatched lengths | plain `zip` silently drops the extras |
| `self.receptive_field = ...` | derived in one place, so the loader's warm-up and the report can cite it | hard-coding 253 drifts from the dilations |
| `for block in self.blocks: x = block(x)` | rebinding `x` is clear. `nn.Sequential` would also work, but the explicit loop is easier to instrument | — |

**14. Master it.**
1. Make `TCN` accept `dilations=(1, 2, 4, 8, 16, 32, 64)` and check the new receptive field (509) with the autograd
   trick of check line 3.
2. Time `TCN(37)` forward and backward on (480, 37, 576) on `"mps"` and on `"cpu"`. Our measurements: 0.219 s and
   5.55 s. Explain the ratio.

Next: the network is complete. The lessons after this one put it to work: the losses (6), `train` (7), the wrapper
and `score-model` (8). For training, [Lesson 7 §4.0](LESSON_7_THE_TRAINING_LOOP.md) wraps it as `PodTCN`, TCN-P
with a softly bounded log κ: measured, the raw head goes NaN after the switch to the NLL. TCN-EVF builds on it here.
</details>

---

### 4.4 `heading_evidence`: the physics layer

**Study first:**
- §3.2–3.4 above;
- [MATH_EXPLAINED.md §6.2](../../explain/MATH_EXPLAINED.md), the closed form that RIGID uses;
- Worrall et al. 2017, §3 (rotation as a phase);
- 3Blue1Brown, *Euler's formula with introductory group theory*;
- Mitchell 2007, *Common Representational Format* (p. 47) and *Spatial Alignment* (p. 69): ε is the alignment of a
  pod onto the phone's frame, and this function measures it.

**1. What it must do.** It takes `x` (N, 37, T) float32 and returns two things:
- `Evidence.z` (N, 3, 2, T): rate, pose-x and pose-y, each a complex number stored as (re, im), each multiplied by
  $e^{-i\gamma}$ when its pod turns alone by γ;
- `Evidence.context` (N, 38, T), unchanged by any heading turn.

It has no parameters. It must never use `x_pod_phone` inside the context, because that is the one input that turns.

**2. Where it sits.**
`TCNEVF.forward → heading_evidence → torch.linalg.cross, cmul, conj`.

**3. The mental image.** Stand where the phone stands. You see the pod spin and the phone spin. Level both spins
onto the floor and compare their directions: the angle between them is ε, for a pod riding on the pelvis. Do the
same with where the pod's case points.

**4. The mathematics** (symbols in §3.4).
- **Rate evidence.** For a pod rigid with the phone, both turn with one world rate $w$:
  $u = R_{\mathrm{ph}}^{\mathsf T}w$, and $v = M\omega = R_{\mathrm{ph}}^{\mathsf T}Y(-\varepsilon)w$. Since
  $R_{\mathrm{ph}}^{\mathsf T}Y(\alpha)R_{\mathrm{ph}} = \mathrm{Rot}_g(\alpha)$, we get $v = \mathrm{Rot}_g(-\varepsilon)u$.
  So the angle from $\perp v$ to $\perp u$, measured about $g$, is $+\varepsilon$, and
  $z_{\mathrm{rate}} = |\perp u||\perp v|\,e^{i\varepsilon}$.
- **Pose evidence.** The pod's axis $c_k$, levelled, has the complex coordinate $\zeta_k$ in the basis
  $(r_1, r_2 = g\times r_1)$. A turn of the pod by γ turns $\zeta_k$ by $e^{+i\gamma}$, so its conjugate
  $p_k = \bar\zeta_k$ turns like ε, by $e^{-i\gamma}$.
- **Why $r_1$ is the phone's x axis.** The phone frame in `x_phone` is +Z up: its up averages $(-0.029, -0.013,
  0.953)$. So its z axis is nearly vertical, and $|\perp e_z| < 0.2$ on 65.5 % of validation steps. $|\perp e_x| <
  0.2$ on only 0.2 %, and $r_1$ is left unnormalised, so the pose evidence fades smoothly there instead of dividing by
  zero.
- **The context's cross terms** $z_{\mathrm{rate}}\bar p_k/(|z_{\mathrm{rate}}||p_k|)$ cancel the phase. They tell
  the context network where the limb points relative to its own spin, without revealing ε.
- **Checks on real data.** The stored columns are orthonormal to $8.3\cdot10^{-8}$, so $c_3 = c_1\times c_2$ needs no
  Gram–Schmidt (Zhou et al. 2019 is what you would use if a network produced the 6-D). Absent pods and the steps
  before the phone's first message are zeros, so their evidence is exactly zero.
- **At step 26,013 of `val_KIT_12_v0`** (the window ending there):
  - HipsAlt: rate $(0.0490, 0.0865)$, arg 60.46°, against ε = 58.882°;
  - the shin: pose-y $(-0.9758, 0.0069)$, arg 179.60°, against ε = 172.501°.

**5. Notebook questions.**
1. Prove $z_{\mathrm{rate}} \propto e^{i\varepsilon}$ for a rigid pair.
2. Under one pod's turn by γ, what happens to each of the 38 context channels?
3. Why is `x_pod_phone` excluded from the context, but `x_phone` included?
4. What is $z$ for pod 5 in an old-suit session?

**6. Pseudocode, with a shape trace** for N = 480, T = 576:
```text
1  w, g, u ← x[:, 3:6], x[:, 8:11], x[:, 11:14]                 # each (480, 3, 576)
2  c1, c2 ← x[:, 16:19], x[:, 19:22];  c3 ← c1 × c2 (dim 1)      # (480, 3, 576)
3  v ← c1·w_x + c2·w_y + c3·w_z                                  # (480, 3, 576)
4  up, vp ← ⊥u, ⊥v                                               # ⊥a = a − (a·g)g
5  rate ← (up·vp, g·(vp × up))                                   # (480, 2, 576)
6  r1 ← ⊥e_x;  r2 ← g × r1                                       # (480, 3, 576)
7  pose(c) ← (⊥c·r1, −⊥c·r2)    for c1 and c2                    # each (480, 2, 576)
8  z ← stack(rate, pose(c1), pose(c2)) on dim 1                  # (480, 3, 2, 576)
9  mag ← |z| over the (re, im) axis                              # (480, 3, 576)
10 cross ← z_rate · conj(z_pose) / (|z_rate||z_pose| + 1e-6)     # (480, 2, 2, 576)
11 context ← cat(x[:, 0:16], x[:, 22:37], log1p(mag), cross flattened)   # (480, 38, 576)
```

**7. Probes.**
```python
>>> a, b = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
>>> torch.linalg.cross(a, b)                    # the default dim is -1, which is time here
RuntimeError: linalg.cross: inputs dimension -1 must have length 3. Got 4 and 4
>>> tuple(torch.linalg.cross(a, b, dim=1).shape)
(2, 3, 4)
>>> torch.linalg.cross(torch.tensor([[1.0, 0, 0]]), torch.tensor([[0.0, 1, 0]]), dim=1).tolist()   # x × y = z
[[0.0, 0.0, 1.0]]
>>> p = torch.tensor([[[3.0, 0.0], [4.0, 1.0]]]); p.norm(dim=1).tolist()   # pairs on dim 1: |3+4i|, |0+1i|
[[5.0, 1.0]]
>>> [t.tolist() for t in p.unbind(1)]                                      # re and im as two tensors
[[[3.0, 0.0]], [[4.0, 1.0]]]
```

**8. Write it:**
```python
def cmul(a: Tensor, b: Tensor, dim: int = -2) -> Tensor:
    """Complex product of real pairs stored along ``dim`` (size 2: real, imaginary)."""


def conj(a: Tensor, dim: int = -2) -> Tensor:
    """Complex conjugate of real pairs stored along ``dim``."""


class Evidence(NamedTuple):
    z: Tensor        # (N, 3, 2, T): rate, pose-x, pose-y; each turns by e^{-i gamma} when its pod turns by gamma
    context: Tensor  # (N, 38, T): unchanged by any heading turn


def heading_evidence(x: Tensor, eps: float = 1e-6) -> Evidence:
    """TCN-P's (N, 37, T) inputs -> the equivariant evidence and the invariant context. No parameters."""
```

**9. Check** (`check_evidence.py`): a synthetic rigid pair whose ε is known, 0.7 rad:
```python
"""Function 4: heading_evidence, on a synthetic rigid pair whose eps is known: 0.7 rad."""
import math
import torch
from mesqsim.learn.models import heading_evidence

eps = 0.7
c, s = math.cos(-eps), math.sin(-eps)
x = torch.zeros(1, 37, 3)
x[:, 8:11] = torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1)                 # the phone's up
x[:, 11:14] = torch.tensor([0.3, -1.2, 0.4]).view(1, 3, 1)               # the phone's rate
x[:, 3:6] = x[:, 11:14]                                                  # the pod rate, in its own frame
x[:, 16:19] = torch.tensor([c, s, 0.0]).view(1, 3, 1)                    # M = Y(-eps): column 1
x[:, 19:22] = torch.tensor([-s, c, 0.0]).view(1, 3, 1)                   # column 2
x[:, 22] = 1.0
ev = heading_evidence(x)
args = torch.rad2deg(torch.atan2(ev.z[0, :, 1, 0], ev.z[0, :, 0, 0]))
print(tuple(ev.z.shape), tuple(ev.context.shape))                        # 1: shapes
print([round(a, 3) for a in args.tolist()], round(math.degrees(eps), 3)) # 2: rate and pose-x at eps, pose-y 90 deg off
print(bool(torch.isfinite(ev.context).all()), heading_evidence(torch.zeros(1, 37, 3)).z.abs().max().item())  # 3
```

Expected:
```text
(1, 3, 2, 3) (1, 38, 3)
[40.107, 40.107, -49.893] 40.107
True 0.0
```

What line 2 proves: the rate and pose-x evidence point exactly at ε, and pose-y sits 90° behind it (the pod's y
axis). Line 3: no NaN, and zeros in give zeros out.

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. As in §4 above: $v = \mathrm{Rot}_g(-\varepsilon)u$, so the angle from $\perp v$ to $\perp u$ about $g$ is ε.
2. Unchanged:
   - `x_pod` and `x_phone`, because they live in their own frames;
   - the one-hot;
   - the three magnitudes, because a turn about $g$ keeps lengths;
   - the cross terms, because their phases cancel.
3. `x_pod_phone` turns with the pod. With it, the context could learn a function that breaks the equivariance.
   `x_phone` lives in the phone's own frame.
4. Zero: its 6-D and its rates are zero.

**11. Hints.**
1. Write `perp` as a local function of `a`, closing over `g`.
2. A complex number is a pair on its own axis. `torch.stack((re, im), dim=1)` makes (N, 2, T).
3. For the conjugate pose, return `(ap·r1, −ap·r2)`.

**12. Reference.**
```python
def cmul(a: Tensor, b: Tensor, dim: int = -2) -> Tensor:
    """Complex product of real pairs stored along ``dim`` (size 2: real, imaginary)."""
    ar, ai = a.unbind(dim)
    br, bi = b.unbind(dim)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), dim=dim)


def conj(a: Tensor, dim: int = -2) -> Tensor:
    """Complex conjugate of real pairs stored along ``dim``."""
    re, im = a.unbind(dim)
    return torch.stack((re, -im), dim=dim)


class Evidence(NamedTuple):
    z: Tensor        # (N, 3, 2, T): rate, pose-x, pose-y; each turns by e^{-i gamma} when its pod turns by gamma
    context: Tensor  # (N, 38, T): unchanged by any heading turn


def heading_evidence(x: Tensor, eps: float = 1e-6) -> Evidence:
    """TCN-P's (N, 37, T) inputs -> the equivariant evidence and the invariant context. No parameters."""
    w, g, u = x[:, 3:6], x[:, 8:11], x[:, 11:14]          # pod rate (pod), phone up and rate (phone frame)
    c1, c2 = x[:, 16:19], x[:, 19:22]                     # the pod's x and y axes, seen from the phone
    c3 = torch.linalg.cross(c1, c2, dim=1)
    v = c1 * w[:, 0:1] + c2 * w[:, 1:2] + c3 * w[:, 2:3]  # the pod's rate, seen from the phone

    def perp(a: Tensor) -> Tensor:                         # the part of a perpendicular to the phone's up
        return a - (a * g).sum(1, keepdim=True) * g

    up, vp = perp(u), perp(v)
    rate = torch.stack(((up * vp).sum(1), (g * torch.linalg.cross(vp, up, dim=1)).sum(1)), dim=1)  # (N, 2, T)
    e_x = torch.zeros_like(g)
    e_x[:, 0] = 1.0                                        # the phone's own x axis
    r1 = perp(e_x)                                         # ... levelled: the reference direction
    r2 = torch.linalg.cross(g, r1, dim=1)

    def pose(a: Tensor) -> Tensor:                         # conj of a's horizontal direction in (r1, r2)
        ap = perp(a)
        return torch.stack(((ap * r1).sum(1), -(ap * r2).sum(1)), dim=1)

    z = torch.stack((rate, pose(c1), pose(c2)), dim=1)     # (N, 3, 2, T)
    mag = z.norm(dim=2)                                    # (N, 3, T), invariant
    cross = cmul(z[:, :1], conj(z[:, 1:]), dim=2) / (mag[:, :1, None] * mag[:, 1:, None] + eps)  # (N, 2, 2, T)
    context = torch.cat((x[:, 0:16], x[:, 22:37], torch.log1p(mag), cross.flatten(1, 2)), dim=1)  # (N, 38, T)
    return Evidence(z, context)
```

**13. Line by line.**

| line | syntax and why | the pitfall |
|---|---|---|
| `x[:, 3:6]` and the other slices | named slices of the 37 channels (your `pod_inputs` layout); views, so no copy | an off-by-one (`x[:, 16:18]`) gives a 2-vector, and `cross` fails with `inputs dimension 1 must have length 3` |
| `torch.linalg.cross(c1, c2, dim=1)` | the vector axis is 1, not the last one | the default `dim=-1` is time: `RuntimeError: linalg.cross: inputs dimension -1 must have length 3. Got 4 and 4` (probe 1) |
| `c1 * w[:, 0:1] + ...` | `0:1` keeps the axis, (N, 1, T), so it broadcasts over the 3 components | `w[:, 0]` drops it, (N, T): a broadcast error, or a wrong result if N = 3 |
| `def perp(a)` inside | a closure over `g` keeps the formula readable and local | a module-level `perp(a, g)` is fine too; never use a lambda (ruff E731) |
| `(g * cross(vp, up)).sum(1)` | the signed sine about $g$; its order (vp, up) gives $+\varepsilon$ | (up, vp) flips the sign. The check's line 2 then shows −40.107 |
| `e_x[:, 0] = 1.0` on `zeros_like(g)` | the same device and dtype as `g`, with no constant tensor to move | `torch.tensor([1, 0, 0])` is int64 on the CPU: a device or dtype error on `"mps"` |
| `-(ap * r2).sum(1)` | the conjugate, so that the pose evidence turns like ε | without the minus, the pose evidence turns the other way, and the equivariance check fails (−30° becomes a mix) |
| `/ (... + eps)` | safe when either magnitude is zero (absent pods, a still phone) | without eps: NaN in the context, and NaN in every gradient |
| `NamedTuple` return | named fields, immutable, unpackable (Fluent Python, ch. 5) | returning a dict invites typos in keys |

**14. Master it.**
1. Add a fourth evidence: the pod's z axis ($c_3$) as pose evidence. Update `N_EVIDENCE`, `N_CONTEXT` and the cross
   terms, and prove it still turns by $e^{-i\gamma}$.
2. Recompute the §3.2 table for pod 13 (the right shin) with your function on the validation split. The rate offset
   while walking should come out at −25.0° (R = 0.26), and the pose-y offset at −2.2° (R = 0.55).

Next: a filter that remembers the evidence.
</details>

---

### 4.5 `vm_scan`: the learned von Mises filter

**Study first:**
- [MATH_EXPLAINED.md §9](../../explain/MATH_EXPLAINED.md), Step 2's filter;
- Kurz et al. 2016, §II–III;
- Mitchell 2007, *Bayesian Inference* (p. 115) and *Sequential Bayesian Inference* (p. 173), then §3.8's bridge from
  Gaussian to von Mises fusion;
- Orvieto et al. 2023, §3 (linear recurrences);
- the PyTorch notes *Autograd mechanics* (in-place operations).

**1. What it must do.** It takes `e` (N, 2, T) (a complex evidence per step) and `lam` (N, T) in (0, 1). It returns
`h` (N, 2, T) with $h_t = \lambda_t h_{t-1} + e_t$ and $h_{-1} = 0$. It is causal, and differentiable in both inputs.

**2. Where it sits.**
`TCNEVF.forward → vm_scan` (a loop over T).

**3. The mental image.** A leaky bucket of arrows: each step pours in the new evidence arrow, and a little leaks out
first. Arrows that agree pile up into a long arrow (a confident belief); arrows that disagree cancel.

**4. The mathematics.**
- **Unrolled:** $h_t = \sum_{\tau\le t}\big(\prod_{s=\tau+1}^{t}\lambda_s\big)e_\tau$. With a constant λ it is an
  exponential moving sum, with a memory of about $1/(1-\lambda)$ steps.
- **The update.** A von Mises belief $\propto e^{\kappa\cos(x-\mu)}$ has the natural parameter $\kappa e^{i\mu}$.
  Multiplying two beliefs adds them, so $+e_t$ is an exact Bayesian update.
- **The prediction.** It keeps the mean and multiplies the mean resultant by $e^{-q\Delta t/2}$, so $\lambda =
  e^{-q\Delta t/2}$ in the weak-belief regime.
- **At initialisation**, λ = 0.99005: a memory of about 100 steps (3.1 s), and $q = -2\ln\lambda/\Delta t = 0.640$
  rad²/s at 32 Hz.
- **The impulse example.** With λ = 0.5 and $e = [1, 0, 0, 0, 0]$ (real parts), $h = [1, 0.5, 0.25, 0.125, 0.0625]$.

**5. Notebook questions.**
1. Unroll $h_3$ for $\lambda_t \equiv 0.5$ and $e = (1, 1, 1, 1)$.
2. Why does adding $\kappa e^{i\mu}$ multiply the densities?
3. What goes wrong if the loop updates `h` in place?
4. Which λ gives a memory of 30 s at 32 Hz?

**6. Pseudocode, with a shape trace** for (480, 2, 576):
```text
1  h ← zeros (N, 2)                  # (480, 2), same dtype and device as e
2  for t in 0 .. T−1:
3      h ← lam[:, t] · h + e[:, :, t]    # a NEW tensor every step: (480, 2)
4      append h
5  return stack(outs, on the last axis)   # (480, 2, 576)
```

**7. Probes.**
```python
>>> e = torch.zeros(1, 2, 4); e[0, 0, 0] = 1.0; lam = torch.full((1, 4), 0.5)
>>> h = torch.zeros(1, 2); outs = []
>>> for t in range(4):
...     h *= lam[:, t, None]; h += e[..., t]; outs.append(h)      # IN PLACE: every entry is the same tensor
>>> torch.stack(outs, -1)[0, 0].tolist()                          # silently wrong, no error raised
[0.125, 0.125, 0.125, 0.125]
>>> h = torch.zeros(1, 2); outs = []
>>> for t in range(4):
...     h = lam[:, t, None] * h + e[..., t]; outs.append(h)       # a new tensor each step
>>> torch.stack(outs, -1)[0, 0].tolist()
[1.0, 0.5, 0.25, 0.125]
```

**8. Write it:**
```python
def vm_scan(e: Tensor, lam: Tensor) -> Tensor:
    """The causal resultant recursion h_t = lam_t * h_{t-1} + e_t with h_{-1} = 0: (N, 2, T), (N, T) -> (N, 2, T)."""
```

**9. Check** (`check_scan.py`):
```python
"""Function 5: vm_scan, the resultant recursion."""
import torch
from mesqsim.learn.models import vm_scan

e = torch.zeros(1, 2, 5)
e[0, 0, 0] = 1.0
print(vm_scan(e, torch.full((1, 5), 0.5))[0, 0].tolist())                # 1: an impulse decays by lam
torch.manual_seed(0)
e = torch.randn(3, 2, 50, requires_grad=True)
lam = torch.rand(3, 50)
h = vm_scan(e, lam)
e2 = e.detach().clone()
e2[..., 30:] = 0.0
print(tuple(h.shape), torch.equal(h[..., :30], vm_scan(e2, lam)[..., :30]))  # 2: shape; causal
h.sum().backward()
print(bool(torch.isfinite(e.grad).all()), round(float(e.grad[0, 0, -1]), 4))  # 3: gradients flow; the last step's is 1
```

Expected:
```text
[1.0, 0.5, 0.25, 0.125, 0.0625]
(3, 2, 50) True
True 1.0
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. $h_3 = 1 + 0.5 + 0.25 + 0.125 = 1.875$.
2. $\kappa_1\cos(x-\mu_1) + \kappa_2\cos(x-\mu_2) = \mathrm{Re}\big[(\kappa_1e^{i\mu_1} + \kappa_2e^{i\mu_2})e^{-ix}\big]$:
   one cosine whose natural parameter is the sum.
3. Every appended entry is one aliased tensor: all equal the last value (probe 1), silently.
4. $1/(1-\lambda) = 960$ gives $\lambda \approx 0.99896$.

**11. Hints.**
1. `e.new_zeros(e.shape[:2])` starts `h` on the right device and dtype.
2. `lam[:, t, None]` makes (N, 1), which broadcasts over the pair.
3. `torch.stack(out, dim=-1)`.

**12. Reference.**
```python
def vm_scan(e: Tensor, lam: Tensor) -> Tensor:
    """The causal resultant recursion h_t = lam_t * h_{t-1} + e_t with h_{-1} = 0: (N, 2, T), (N, T) -> (N, 2, T)."""
    h = e.new_zeros(e.shape[:2])
    out = []
    for t in range(e.shape[-1]):
        h = lam[:, t, None] * h + e[..., t]
        out.append(h)
    return torch.stack(out, dim=-1)
```

**13. Line by line.**

| line | syntax and why | the pitfall |
|---|---|---|
| `e.new_zeros(e.shape[:2])` | inherits the dtype and device: CPU, MPS, float32, float64 | `torch.zeros(n, 2)` is float32 on the CPU, which breaks on `"mps"` or in float64 checks |
| `h = lam[:, t, None] * h + e[..., t]` | rebinding creates a new tensor; autograd keeps every step | `h *= ...`: silently wrong outputs (probe 1) |
| `out.append(h)`, then `torch.stack(out, -1)` | build a list, stack once | preallocating `torch.empty` and assigning `out[..., t] = h` works too; mind in-place rules |
| a Python loop over T = 576 | clear, and cheap next to the convolutions: TCN-EVF costs 0.288 s per batch on the GPU, against TCN-P's 0.219 s | for T in the tens of thousands, use a parallel scan (drill 1) |

**14. Master it.**
1. **The parallel scan.** With $L_t = \sum_{s\le t}\log\lambda_s$ (`torch.cumsum`), $h_t = e^{L_t}\sum_{\tau\le t}
   e^{-L_\tau}e_\tau$. Implement it in chunks of 64 steps so that $e^{-L}$ cannot overflow. Then match the loop to
   $10^{-5}$ (Martin & Cundy 2018; Blelloch 1990).
2. Write a test: for constant λ and constant $e$, $h_t \to e/(1-\lambda)$. Check it to $10^{-4}$ at t = 5,000.
3. **Exact prediction, and its price** (§3.8).
   - Replace the constant shrink by the Gaussian prediction, reading $s\lvert h\rvert$ as κ:
     $h_t = h_{t-1}/(1 + s\lvert h_{t-1}\rvert\,q_t\Delta t) + e_t$, with $q_t > 0$ from the context.
   - Show that $s\lvert h_t\rvert$ then follows $\kappa' = 1/(1/\kappa + q\Delta t)$ before the update.
   - Show that it stays equivariant: $\lvert h\rvert$ does not change under a turn.
   - Explain why drill 1's parallel scan no longer applies: the recursion is now nonlinear in $h$.

Next: assemble the network.
</details>

---

### 4.6 `TCNEVF`: the network designed for Mesquite

**Study first:**
- Mitchell 2007, *Architecture* (p. 29): where TCN-EVF fuses;
- *Robust Statistics* (p. 155): why each evidence is bounded;
- *Ensemble Learning* (p. 221): how weighted evidences combine;
- §3.8.

**1. What it must do.** It takes (N, 37, T) and returns (N, 3, T) = (Re h, Im h, log κ̂), with log κ̂ in [−5, 12]. It
holds 146,184 parameters: TCN(38 → 7) plus one scalar. It is causal, and exactly equivariant to one pod's turn. It
can replace TCN-P directly in Lessons 6–8.

**2. Where it sits.**
`your wrapper, train → TCNEVF.forward → heading_evidence → TCN (the context) → cmul → vm_scan`.

**3. The mental image.** A judge (the context TCN) who never sees the answer. The judge only decides how much to
trust each witness (the three evidences), how to correct each witness's known bias (a phase), and how fast to forget
(λ). The answer is wherever the trusted, corrected testimony piles up.

**4. The mathematics.**
- **The equations** are in §3.4; the proofs of the three guarantees are in §3.5.
- **The initialisation.** The forgetting bias is $b = \log(e^{1/100} - 1) = -4.6002$, so λ starts at 0.99005.
- **The parameter count:** TCN(38 → 7) has 7,360 + 12,352 + 2,496 = 22,208 in block 1, 123,520 in blocks 2–6, and
  $64\cdot7 + 7 = 455$ in the head: 146,183. With `log_scale`, 146,184.
- **The worked equivariance.** With random weights, turning every pod by 30° shifts the output by −30.000°, and the
  largest change of log κ̂ is below $10^{-4}$.

**5. Notebook questions.**
1. Why may the gains be *complex*, but λ must be *real*?
2. What do the wrapper's θ and κ come out as before any evidence arrives?
3. Prove that the norm nonlinearity $z/(1 + |z|)$ keeps the equivariance.
4. Which part would you remove to get "TCN-P on evidence"? And which to get "a filter without context"?

**6. Pseudocode, with a shape trace** for (480, 37, 576):
```text
__init__:
1  context ← TCN(38, 64, 3, dilations, out_features = 7)       # gains 3×2, forgetting 1
2  log_scale ← Parameter(0.0)
3  set context.head.bias[−1] ← log(expm1(1/100))               # λ ≈ 0.99 at the start
forward(x):                                                      # (480, 37, 576)
4  ev ← heading_evidence(x)                                     # z (480, 3, 2, 576), context (480, 38, 576)
5  out ← context(ev.context)                                    # (480, 7, 576)
6  gains ← out[:, :6] unflattened to (3, 2)                     # (480, 3, 2, 576)
7  lam ← exp(−softplus(out[:, 6]))                              # (480, 576), in (0, 1)
8  zn ← z / (1 + |z|)                                           # (480, 3, 2, 576)
9  e ← Σ_k cmul(gains, zn)                                      # (480, 2, 576)
10 h ← vm_scan(e, lam)                                          # (480, 2, 576)
11 logκ ← clamp(log_scale + log(|h| + 1e−12), −5, 12)           # (480, 1, 576)
12 return cat(h, logκ)                                          # (480, 3, 576)
```

**7. Probes.**
```python
>>> tuple(torch.randn(2, 7, 5)[:, :6].unflatten(1, (3, 2)).shape)
(2, 3, 2, 5)
>>> [round(v, 6) for v in torch.exp(-F.softplus(torch.tensor([-10.0, 0.0, 10.0]))).tolist()]   # λ's range
[0.999955, 0.5, 4.5e-05]
>>> round(math.log(math.expm1(0.01)), 4)       # the bias that starts λ at e^{-0.01}
-4.6002
>>> torch.tensor([0.0]).log().tolist(), torch.tensor([1e-12]).log().clamp(-5.0, 12.0).tolist()
([-inf], [-5.0])
```

**8. Write it:**
```python
class TCNEVF(nn.Module):
    """TCN-EVF: heading evidence weighted by an invariant TCN and integrated by a learned von Mises filter.

    (N, 37, T) -> (N, 3, T): the resultant's two components (an unnormalised cos, sin) and log kappa, as TCN-P.
    """

    def __init__(self, channels: int = 64, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32), memory_steps: float = 100.0) -> None: ...

    def forward(self, x: Tensor) -> Tensor: ...
```

**9. Check** (`check_evf.py`); the turned-pod property needs no training:
```python
"""Function 6: TCNEVF. The turned-pod property holds for any weights, so no training is needed to check it."""
import math
import torch
from mesqsim.learn.models import TCNEVF


def turn_pod(x, gamma):
    """Turn every sequence's pod by gamma about the phone's up: its two columns rotate (Rodrigues)."""
    g, y = x[:, 8:11], x.clone()
    for sl in (slice(16, 19), slice(19, 22)):
        a = x[:, sl]
        y[:, sl] = (a * math.cos(gamma) + torch.linalg.cross(g, a, dim=1) * math.sin(gamma)
                    + g * (g * a).sum(1, keepdim=True) * (1 - math.cos(gamma)))
    return y


torch.manual_seed(0)
net = TCNEVF().eval()
x = torch.randn(2, 37, 300)
x[:, 8:11] = torch.nn.functional.normalize(x[:, 8:11] + torch.tensor([0, 0, 3.0]).view(1, 3, 1), dim=1)
a = torch.nn.functional.normalize(x[:, 16:19], dim=1)
b = x[:, 19:22] - (a * x[:, 19:22]).sum(1, keepdim=True) * a
x[:, 16:19], x[:, 19:22] = a, torch.nn.functional.normalize(b, dim=1)
print(sum(p.numel() for p in net.parameters()), tuple(net(x).shape))     # 1: size; the contract's shape
with torch.no_grad():
    o, o2 = net(x), net(turn_pod(x, math.radians(30.0)))
    d = torch.atan2(o2[:, 1], o2[:, 0]) - torch.atan2(o[:, 1], o[:, 0])
    d = torch.remainder(d + math.pi, 2 * math.pi) - math.pi                 # wrapped into [-pi, pi)
print(round(math.degrees(d.mean().item()), 3), (o2[:, 2] - o[:, 2]).abs().max().item() < 1e-4)  # 2: -30; kappa kept
x3 = x.clone()
x3[..., 200:] = 0.0
with torch.no_grad():
    print(torch.allclose(net(x3)[..., :200], o[..., :200], atol=1e-6))  # 3: causal
```

Expected:
```text
146184 (2, 3, 300)
-30.0 True
True
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. A complex gain is a rotation plus a scale, and it commutes with the turn $e^{-i\gamma}$. A complex λ would also
   commute, but it would rotate memories as they age. A real λ keeps the filter's meaning: it shrinks and never
   turns.
2. $h = 0$, so θ = atan2(0, 0) = 0 and log κ̂ is clamped to −5 (κ = 0.0067): uncertain, as it should be.
3. $|e^{-i\gamma}z| = |z|$, so $\nu(e^{-i\gamma}z) = e^{-i\gamma}\nu(z)$.
4. For "TCN-P on evidence", replace `vm_scan` by $h = e$ (λ ≡ 0). For "a filter without context", give the context
   only the one-hot.

**11. Hints.**
1. Reuse `TCN`: `TCN(N_CONTEXT, channels, kernel_size, dilations, out_features=2 * N_EVIDENCE + 1)`.
2. Initialise under `torch.no_grad()` with `.fill_`.
3. `cmul(gains, z, dim=2).sum(1)` sums over the three evidences.

**12. Reference.**
```python
class TCNEVF(nn.Module):
    """TCN-EVF: heading evidence weighted by an invariant TCN and integrated by a learned von Mises filter.

    (N, 37, T) -> (N, 3, T): the resultant's two components (an unnormalised cos, sin) and log kappa, as TCN-P.
    """

    def __init__(self, channels: int = 64, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32), memory_steps: float = 100.0) -> None:
        super().__init__()
        self.context = TCN(N_CONTEXT, channels, kernel_size, dilations, out_features=2 * N_EVIDENCE + 1)
        self.log_scale = nn.Parameter(torch.zeros(()))
        with torch.no_grad():                              # start with lam = exp(-1/memory_steps)
            self.context.head.bias[-1].fill_(math.log(math.expm1(1.0 / memory_steps)))

    def forward(self, x: Tensor) -> Tensor:
        ev = heading_evidence(x)
        out = self.context(ev.context)                                         # (N, 7, T)
        gains = out[:, : 2 * N_EVIDENCE].unflatten(1, (N_EVIDENCE, 2))         # (N, 3, 2, T)
        lam = torch.exp(-F.softplus(out[:, -1]))                               # (N, T), in (0, 1)
        z = ev.z / (1.0 + ev.z.norm(dim=2, keepdim=True))                      # norm nonlinearity
        h = vm_scan(cmul(gains, z, dim=2).sum(1), lam)                         # (N, 2, T)
        log_kappa = (self.log_scale + torch.log(h.norm(dim=1, keepdim=True) + 1e-12)).clamp(*LOG_KAPPA_RANGE)
        return torch.cat((h, log_kappa), dim=1)
```

**13. Line by line.**

| line | syntax and why | the pitfall |
|---|---|---|
| `self.context = TCN(...)` | composition: the reference you tested is reused, and its tests cover it | copying TCN's code duplicates bugs |
| `nn.Parameter(torch.zeros(()))` | a 0-d learnable scalar, registered automatically | a plain tensor attribute is not trained and not saved |
| `with torch.no_grad(): ...fill_(...)` | an in-place change to a parameter must not be recorded by autograd | without `no_grad`: `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation` |
| `math.log(math.expm1(1 / memory_steps))` | the inverse of softplus, so that $\lambda_0 = e^{-1/\text{memory}}$ | `math.log(math.exp(x) - 1)` loses precision for small x; `expm1` does not |
| `.unflatten(1, (N_EVIDENCE, 2))` | splits 6 channels into (3 evidences, re/im) with no copy | `.view(...)` on a non-contiguous slice can fail; `unflatten` handles it |
| `torch.exp(-F.softplus(.))` | always in (0, 1), smooth, and able to reach 0.9999 (memory ≫ 1 s) | `torch.sigmoid` is also (0, 1) but saturates more slowly near 1 |
| `ev.z / (1 + norm)` | bounded evidence, equivariant (answer 3) | `z / norm` divides by zero for absent pods |
| `+ 1e-12` inside the log, then `.clamp(*LOG_KAPPA_RANGE)` | no `log(0) = -inf` (probe 4); the documented range | clamping inside the loss instead breaks Lesson 6's test (κ up to $10^7$) |
| `torch.cat((h, log_kappa), dim=1)` | the contract's (N, 3, T): Lesson 6's losses normalise the first two channels | returning `arg h` directly loses the magnitude the loss needs |

**14. Master it.**
1. **Ablations as flags.** Add `use_pose: bool = True`, `use_filter: bool = True` and `real_gains: bool = False`.
   With them, §8's ablations are three runs, and every flag must keep the equivariance check passing.
2. **The kit's turned-pod test, untrained.** Wrap an untrained `TCNEVF` as a contract model (Lesson 8's wrapper),
   then run `MESQ_TEST_TCNP=<module>:<Class> python -m pytest tests/test_model_kit.py -k follows`. It passed in our
   scratch run, before any training.

Next: Lesson 6, the losses. Your two networks already return what they need.
</details>

---

## 5. The tests you write yourself

**The model test.** Put these in `tests/test_models.py`. They need no data. Like the kit's tests, they skip cleanly
where torch or your `models.py` is missing (CLAUDE.md rule 6).

```python
import math

import pytest

torch = pytest.importorskip("torch")
models = pytest.importorskip("mesqsim.learn.models")


def _turn_pod(x, gamma):
    g, y = x[:, 8:11], x.clone()
    for sl in (slice(16, 19), slice(19, 22)):
        a = x[:, sl]
        y[:, sl] = (a * math.cos(gamma) + torch.linalg.cross(g, a, dim=1) * math.sin(gamma)
                    + g * (g * a).sum(1, keepdim=True) * (1 - math.cos(gamma)))
    return y


@pytest.mark.parametrize("gamma_deg", [30.0, 90.0, 180.0])
def test_tcnevf_turns_with_one_pod(gamma_deg):
    torch.manual_seed(0)
    net = models.TCNEVF().eval()
    x = torch.randn(2, 37, 200)
    x[:, 8:11] = torch.nn.functional.normalize(x[:, 8:11] + torch.tensor([0, 0, 3.0]).view(1, 3, 1), dim=1)
    with torch.no_grad():
        o, o2 = net(x), net(_turn_pod(x, math.radians(gamma_deg)))
    d = torch.atan2(o2[:, 1], o2[:, 0]) - torch.atan2(o[:, 1], o[:, 0]) + math.radians(gamma_deg)
    d = torch.remainder(d + math.pi, 2 * math.pi) - math.pi
    assert d.abs().max() < math.radians(0.01)
```

**The tests to write next:**
1. `heading_evidence` recovers ε for synthetic rigid pairs over 100 random ε and $g$, within $10^{-5}$.
2. `TCNEVF`'s parameter count is 146,184.
3. `TCNEVF` is causal: change the inputs after step 150, and nothing before it moves.
4. `vm_scan` matches its unrolled sum for random λ and $e$.

## 6. Conventions and style

- **Shapes in docstrings and comments**, `# (N, 3, 2, T)`: the one "what" comment that pays for itself in tensor code.
- **Radians inside**, degrees only in prints; units in names where a unit exists (`log_kappa`, `memory_steps`).
- **No magic numbers.** `N_EVIDENCE`, `N_CONTEXT` and `LOG_KAPPA_RANGE` are named, with their reasons.
- **Composition over copying.** TCN-EVF owns a TCN.
- **Pure functions** where possible: `heading_evidence`, `cmul` and `vm_scan` hold no state.
- **ruff with line length 120**, hand-formatted. Never run `ruff format` on this repository.
- **Determinism in tests:** `torch.manual_seed(0)`, and float64 where a tolerance must be tight.

## 7. Usual mistakes

| what you see | the cause | the fix |
|---|---|---|
| `test_parameter_counts_by_hand` says 195 | the blocks are in a plain list | `nn.ModuleList` |
| the count is off by 2·64 per block | a normalisation layer | remove it; the brief's counts have none |
| `The size of tensor a (576) must match the size of tensor b (574)` | padding of k − 1 instead of (k − 1)·d | `left = (kernel_size - 1) * dilation` |
| the receptive-field test fails at the first assertion | `padding="same"` (look-ahead) | pad on the left only |
| `linalg.cross: inputs dimension -1 must have length 3` | `cross` without `dim=1` | `torch.linalg.cross(a, b, dim=1)` |
| the equivariance check shifts by +γ instead of −γ | the pose evidence is not conjugated, or the cross product's order is reversed | `-(ap * r2).sum(1)`; `cross(vp, up)` |
| NaN after a few steps | a division by a zero magnitude | `+ eps`, `1 + norm` |
| filter outputs that are all equal | an in-place update in `vm_scan` | rebind `h = ...` |

## 8. Train and compare (with Lessons 6–8)

**Training.**
- **Same loop, same losses.** `train(model, ...)` from Lesson 7 takes either network. Start with `cos_loss` for 2
  epochs, then `von_mises_nll`, on the 1/4 part.
- **Speed.** An epoch of the 1/4 part is 380 batches (LEARN_THE_MODEL G6). At the measured 0.219 s (TCN-P) and
  0.288 s (TCN-EVF) per batch on the GPU, that is about 1.4 and 1.8 minutes of compute. Your loader delivers a batch
  every 0.092 s with 4 workers (WORKLOG, 2026-11-24), so it should keep up. This is a product of measurements, not a
  timed epoch. G6's "about 6 min" was an estimate made before any network existed; time your first epoch and keep
  whichever is true.

**The comparison**, on validation with `score-model` (Lesson 8), at equal budgets and three seeds:

| run | what it tests |
|---|---|
| TCN-P | the reference |
| TCN-EVF | the full design |
| TCN-EVF, `use_pose=False` | how much pose evidence adds (R1) |
| TCN-EVF, `use_filter=False` (λ ≡ 0) | memory beyond 7.9 s (R4) |
| TCN-EVF, `real_gains=True` | context-dependent phase correction (R3) |

**What to report.**
- The median ε error per pod and per joint type.
- The strata: walking, after a limb restart, time since boot.
- Coverage of the 68 % and 95 % intervals (H5).
- The paired difference over held-out subjects, with a bootstrap interval (Efron & Tibshirani 1993).
- The numbers to beat on test, only at the end: RIGID+GEO 29.69°, RIGID+B1 43.25° (`docs/RESULTS_STEP3.md`).

## 9. Self-check

1. **Why can TCN-P not pass the turned-pod test before training, while TCN-EVF can?** TCN-P's output is an arbitrary
   function of `x_pod_phone`. TCN-EVF's phase *is* the evidence's phase, and only invariant inputs weight it.
2. **What does the filter add over the receptive field?** Memory of the last confident evidence through still
   periods longer than 7.9 s, with learned forgetting after gaps and restarts.
3. **Why is the thigh's rate evidence worse than chance in §3.2, and why does that not doom it?** While walking its
   offset is 180°, consistently (R = 0.46). A context-dependent complex gain of −1 turns it into good evidence.
4. **Why float64 in the receptive-field test?** The edge of the receptive field moves the output by about
   $10^{-8}$, below float32 `allclose`'s tolerance.
5. **What would break the exact equivariance?** Any context channel that turns with the pod: `x_pod_phone`, an
   uncancelled phase, or a complex λ that depends on non-invariant inputs.

## 10. What is next

**Before you leave this lesson:**
- `check_*.py` all print their expected output, and `ruff` is clean;
- the kit's network tests pass, and so does your `tests/test_models.py`;
- `mesqsim/learn/models.py` is committed on a branch (never weights).

**Then [Lesson 6, the losses](LESSON_6_THE_LOSSES.md), and [Lesson 7, the training loop](LESSON_7_THE_TRAINING_LOOP.md).**
Ask for a line-by-line review of your `models.py` whenever you like.

## 11. References: watch, read, code

### Watch
- A. Karpathy, *Building makemore Part 5: Building a WaveNet* (2022), in *Neural Networks: Zero to Hero*:
  <https://karpathy.ai/zero-to-hero.html>. It covers dilated causal convolutions and `torch.nn` modules.
- A. Ng, *Deep Learning Specialization*, Course 4 (<https://www.coursera.org/learn/convolutional-neural-networks>):
  week 1 (padding, convolutions) and week 2 (*Residual Networks*, *Why ResNets Work?*, *Networks in Networks and
  1×1 Convolutions*).
- 3Blue1Brown, *But what is a convolution?* (2022): <https://www.3blue1brown.com/lessons/convolutions>. Also
  *Euler's formula with introductory group theory* (2017), for rotations as complex phases.
- E. Bekkers, *Group Equivariant Deep Learning* (UvA, 2022), lectures and slides: <https://uvagedl.github.io>. Block 1
  is motivation and group theory; block 2 is steerable convolutions, which is the theory behind §3.5.

### Read: the network
- A. van den Oord et al. (2016). WaveNet: A generative model for raw audio. arXiv:1609.03499. §2.1, dilated causal
  convolutions.
- S. Bai, J. Z. Kolter, V. Koltun (2018). An empirical evaluation of generic convolutional and recurrent networks for
  sequence modeling. arXiv:1803.01271. §3, the TCN; our block drops their weight norm.
- K. He, X. Zhang, S. Ren, J. Sun (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778.
- K. He, X. Zhang, S. Ren, J. Sun (2015). Delving deep into rectifiers. *ICCV 2015*. Kaiming initialisation,
  PyTorch's default, which explains the $10^{-8}$ edge of §4.3.
- T. Salimans, D. P. Kingma (2016). Weight normalization. *NeurIPS 2016*. S. Ioffe, C. Szegedy (2015). Batch
  normalization. *ICML 2015*. Why neither is used here.

### Read: the design of TCN-EVF
- D. E. Worrall, S. J. Garbin, D. Turmukhambetov, G. J. Brostow (2017). Harmonic networks: Deep translation and
  rotation equivariance. *CVPR 2017*. doi:10.1109/CVPR.2017.758. Rotation as a phase; norm nonlinearities.
- T. Cohen, M. Welling (2016). Group equivariant convolutional networks. *ICML 2016*. M. Weiler, G. Cesa (2019).
  General E(2)-equivariant steerable CNNs. *NeurIPS 2019*. arXiv:1911.08251.
- S. Herath, H. Yan, Y. Furukawa (2020). RoNIN: Robust neural inertial navigation in the wild. *ICRA 2020*,
  3146–3152. The heading-agnostic frame for inertial learning.
- W. Liu et al. (2020). TLIO: Tight learned inertial odometry. *IEEE Robotics and Automation Letters*.
  doi:10.1109/LRA.2020.3007421. A network's measurement and uncertainty fused in a filter.
- T. Haarnoja, A. Ajay, S. Levine, P. Abbeel (2016). Backprop KF: Learning discriminative deterministic state
  estimators. *NeurIPS 2016*. A filter trained end to end.
- G. Kurz, I. Gilitschenski, U. D. Hanebeck (2016). Recursive Bayesian filtering in circular state spaces. *IEEE
  Aerospace and Electronic Systems Magazine* 31(3), 70–87. doi:10.1109/MAES.2016.150083.
- K. V. Mardia, P. E. Jupp (2000). *Directional Statistics*. Wiley. The von Mises family, natural parameters and
  resultants.
- A. Orvieto et al. (2023). Resurrecting recurrent neural networks for long sequences. *ICML 2023*, PMLR 202,
  26670–26698. The LRU: linear, diagonal recurrences.
- A. Gu, T. Dao (2023). Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752.
  Input-dependent (selective) forgetting.
- E. Martin, C. Cundy (2018). Parallelizing linear recurrent neural nets over sequence length. *ICLR 2018*.
  arXiv:1709.04057. G. E. Blelloch (1990). Prefix sums and their applications. CMU-CS-90-190.
- Y. Zhou, C. Barnes, J. Lu, J. Yang, H. Li (2019). On the continuity of rotation representations in neural networks.
  *CVPR 2019*. The 6-D inputs, and Gram–Schmidt.
- S. Prokudin, P. Gehler, S. Nowozin (2018). Deep directional statistics. *ECCV 2018*. Von Mises outputs (Lesson 6).
- L. Beyer, A. Hermans, B. Leibe (2015). Biternion nets: Continuous head pose regression from discrete training
  labels. *GCPR 2015*. Predict $(\cos, \sin)$, never a raw angle.
- M. M. Bronstein, J. Bruna, T. Cohen, P. Veličković (2021). Geometric deep learning. arXiv:2104.13478. Symmetry as a
  design principle, at book length.

### Read: sensor fusion
- H. B. Mitchell (2007). *Multi-Sensor Data Fusion: An Introduction*. Springer. doi:10.1007/978-3-540-71559-7.
  The textbook frame for §3 and §4.4–4.6; §3.8 maps its chapters onto this lesson.
  - **Before this lesson:** *Sensors* (p. 15), *Architecture* (p. 29), *Spatial Alignment* (p. 69) and *Temporal
    Alignment* (p. 83).
  - **With §4.5:** *Bayesian Inference* (p. 115) and *Sequential Bayesian Inference* (p. 173).
  - **Before Step 4:** *Robust Statistics* (p. 155), *Bayesian Decision Theory* (p. 201) and *Ensemble Learning*
    (p. 221).

### The system
- [docs/explain/MATH_EXPLAINED.md](../../explain/MATH_EXPLAINED.md) §6.2 (the closed form) and §9 (the von Mises
  filter); [mesqsim/learn/rigid.py](../../../mesqsim/learn/rigid.py) (RIGID);
  [DATASET_CARD.md](../DATASET_CARD.md) §5 (the inputs); Step 3 brief
  [§7.2–7.4](../../brief/STEP3_BRIEF.md).
- D. Laidig, T. Seel (2023). VQF. *Information Fusion* 91, 187–204. Why each pod's north drifts.

### Code and style
- PyTorch: *Build the Neural Network* (<https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html>);
  `torch.nn.Conv1d`, `torch.nn.ModuleList`, `torch.nn.functional.pad`, `torch.linalg.cross`
  (<https://docs.pytorch.org/docs/stable/>); *Autograd mechanics*, on in-place operations
  (<https://docs.pytorch.org/docs/stable/notes/autograd.html>).
- L. Ramalho, *Fluent Python*, 2nd ed., O'Reilly, 2022: ch. 5 (data class builders, `NamedTuple`), ch. 6 (mutable
  defaults), ch. 11 (a Pythonic object).
- A. Karpathy, *A Recipe for Training Neural Networks* (2019): <https://karpathy.github.io/2019/04/25/recipe/>.

## 12. Verification notes

Run from the repository root with `.venv/bin/python` on 2026-11-25. The reference code was a scratch file outside the
repository; it was used in a scratch copy of the package and is not in `mesqsim/learn/`.

- **The evidence (§3.2).** Over the 74 validation sessions, at every step with a valid ε:
  - rate evidence summed over 256-step windows every 32 steps, with the median $|\arg - \varepsilon|$;
  - the offset and R from the mean of unit vectors $e^{i(\arg z - \varepsilon)}$; "walking" means `strata/motion` is
    4;
  - pose evidence at every 8th step.
- **The phone frame.** Up in the phone frame averages $(-0.029, -0.013, 0.953)$ over the steps with a message.
  $|\perp e_x| < 0.2$ on 0.2 % of them, $|\perp e_z| < 0.2$ on 65.5 %. `x_phone` and `x_pod_phone` are all zero on
  the 33,887 validation steps before the phone's first message. The stored columns are orthonormal to
  $8.3\cdot10^{-8}$.
- **The worked step.** The window [25438, 26014) of `val_KIT_12_v0`, its last step: the values of §4.4 and §3.2.
- **Counts and shapes.** 142,595, 145,667 and 146,184 parameters; block 1 has 21,952 and block 2 24,704.
- **The receptive field.** The earliest input with a non-zero gradient at step 399 is 147, for seeds 0–3.
  - The largest $|\partial y/\partial x_{147}|$ is between $7.8\cdot10^{-9}$ and $1.6\cdot10^{-8}$ across those seeds.
  - The old float32 test failed for 20 seeds of 20, and its fixed float64 version passes.
  - The fixed test fails for look-ahead padding (its first assertion) and for a missing dilation (its third).
- **Equivariance.** TCN-EVF with random weights (seed 0), on the input of `check_evf.py`, γ = 30°, 90° and 180°:
  - a worst deviation of $1.2\cdot10^{-4}$°, $1.6\cdot10^{-4}$° and $1.8\cdot10^{-4}$°;
  - a largest change of log κ of $5.8\cdot10^{-6}$.

  The test of §5 (columns not orthonormalised) passed with a worst deviation of $2.0\cdot10^{-4}$°. The kit's
  turned-pod test passed for an untrained TCN-EVF behind a scratch contract wrapper.
- **Timing.** One batch (480, 37, 576), forward and the backward of a mean-square output, third repetition:
  - GPU (MPS): TCN-P 0.219 s, TCN-EVF 0.288 s;
  - CPU: 5.55 s and 6.75 s.
- **Fitting one batch.** Windows 40, 80, 120 and 150 of `val_KIT_12_v0` (60 sequences, 12,848 scored cells), Adam at
  3e-3, a cosine loss, 300 steps on the GPU:
  - TCN-P: median error 80.11° → 7.53° → 4.93° → 0.84° at steps 0, 50, 100 and 300;
  - TCN-EVF: 75.31° → 14.49° → 2.49° → 1.80°.
  A throwaway loss and loop were used, not the course's.
- **Probes and errors.** Every output and error message in §4 was produced by running it with torch 2.14.1,
  including the in-place pitfall's silent `[0.125, 0.125, 0.125, 0.125]`.
- **Check scripts.** The six scripts of §4 printed the expected outputs shown, against the scratch reference, and
  pass `ruff` with the repository's settings.
- **Mitchell 2007** (added 2026-11-26). The chapter titles and first pages come from the book's Google Books contents
  (the 2007 edition, 282 pages), because Springer's pages needed a login. Chapter and section numbers were not
  visible there, so the lesson cites titles and pages only.
- **The numbers of §3.8's bridge** (13.0000° and 13.0003°, 399.82, 0.0° and 180.0°, the λκ table) come from a short
  numpy computation run on 2026-11-26.
