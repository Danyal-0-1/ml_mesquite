# Lesson 6, built by you: the losses

Prepared on 2026-11-27 against `main` at `130e391`, with `twin_v1` on this Mac. It expands Lesson 6 of
[LEARN_THE_MODEL.md](../LEARN_THE_MODEL.md) in the format of [LESSON_4_5_THE_MODEL.md](LESSON_4_5_THE_MODEL.md), and
the folder's [README](README.md) gives the order.

**What it covers.** Four functions for `mesqsim/learn/loss.py`, in dependency order, each with a front (contract,
mathematics, probes, a check script and its exact output) and a folded back. Both networks of Lessons 4–5 return
(N, 3, T), so these losses serve TCN-P and TCN-EVF unchanged.

**Where the code goes.** The kit imports `mesqsim.learn.loss` ([tests/test_model_kit.py:46](../../../tests/test_model_kit.py#L46)
and [:63](../../../tests/test_model_kit.py#L63)). The `loss.py` at the repository root is empty, and nothing imports
it.

**Three changes to the course's hints, each measured.**
1. **Select the scored cells first** (`x[mask]`), instead of `(loss · mask).sum() / mask.sum()`.
   - Multiplying by the mask lets a NaN in an unscored cell turn the whole loss into NaN.
   - Even `torch.where` lets an infinite κ in an unscored cell send NaN into the gradient (§11, *Masking*).
2. **Normalise with `F.normalize`**, not "divide by the norm plus ε". Adding ε biases the NLL by κ·ε, so G5's last
   row comes out at −3.3053 instead of −3.3054.
3. **Compute 1 − cos d as half the squared chord** between the two unit vectors. At d = 10⁻³ rad, in float32, the
   dot product gives 4.768372e-07, 5 % off, while the chord gives 5.000001e-07 (the truth is 5.000000e-07).

The reference code in the back is there because your tutoring format asks for it (item 12). It is logged in
`WORKLOG.md` as an exception to CLAUDE.md rule 14.

## How to work through this lesson

```text
read the front ─► notebook questions on paper ─► probes in a REPL ─► write the body (15 min cap)
    ─► run the check script ─► ruff ─► open the back: answers, then hints only if stuck, then compare line by line
```

| step | what | time |
|---|---|---|
| 1 | §1–§3 with a pencil: the circle, the von Mises density, what the NLL teaches κ | 30 min |
| 2 | §4.1 `split_output`; §4.2 `one_minus_cos` | 25 min |
| 3 | §4.3 `cos_loss`. `test_danyals_cos_loss` passes | 20 min |
| 4 | §4.4 `von_mises_nll`. `test_danyals_von_mises_nll_matches_scipy` passes | 30 min |
| 5 | §5, your own tests; then Lesson 7 | — |

---

## 1. The picture

```text
network (N, 3, T) ──► split_output ──► cos_sin (N, T, 2): raw (c, s)       log_kappa (N, T, 1)
batch:  theta (N, T) rad,  mask (N, T) bool  (your loader: the last 320 steps, valid cells only)
              │
              ├─► cos_loss       = mean over the mask of  1 − cos(θ − θ̂)                     ◄ epochs 1–2 (Lesson 7)
              └─► von_mises_nll  = mean over the mask of  κ(1 − cos d) + log 2π + log i0e(κ)  ◄ then
```

## 2. The contract

| | `cos_loss(cos_sin, theta, mask)` | `von_mises_nll(cos_sin, log_kappa, theta, mask)` |
|---|---|---|
| inputs | `cos_sin` (N, T, 2) raw; `theta` (N, T) rad; `mask` (N, T) bool | the same, plus `log_kappa` (N, T, 1) |
| output | a 0-d tensor of the inputs' dtype: the mean over the True cells, 0 when none is True | the same |
| range | [0, 2] | (−∞, ∞): the NLL of a density, negative when confident and right |

**What both must never do.**
- Let an unscored cell enter the arithmetic.
- Clamp log κ. The network clamps it (TCN-EVF, [−5, 12]); the kit tests κ up to 10⁷.
- Change the dtype. The kit passes float64.
- Assume (c, s) has unit length. TCN-EVF's (Re h, Im h) never has.

## 3. The mathematics

### 3.1 An angle is a point on a circle

**Why not squared error.** 179° and −179° are 2° apart, but $(179 - (-179))^2$ says 358°. So the network outputs a
point $(c, s)$, and the angle is read off it: $\hat\theta = \operatorname{atan2}(s, c)$ (Beyer et al. 2015).

**The loss.** With $u = (c, s)/\lVert(c, s)\rVert$ and $t = (\cos\theta, \sin\theta)$, both unit vectors,

$$1 - \cos(\theta - \hat\theta) \;=\; 1 - u\cdot t \;=\; \tfrac12\lVert u - t\rVert^2 \;=\; 2\sin^2\!\tfrac{\theta - \hat\theta}{2}.$$

- **Its range.** 0 when right, 2 when opposite, and smooth everywhere.
- **Its gradient.** It has magnitude $\lvert\sin d\rvert$: it vanishes at d = 0 (the minimum) and at d = π (a saddle).
- **Why the chord.** The chord form never subtracts two numbers close to 1, so it stays exact in float32 for small
  errors, where $1 - u\cdot t$ does not (§4.2, probe 3).

### 3.2 The von Mises density, and its NLL without overflow

**The density.**

$$p(\theta \mid \hat\theta, \kappa) = \frac{e^{\kappa\cos(\theta - \hat\theta)}}{2\pi I_0(\kappa)},
\qquad I_0(\kappa) = \frac{1}{\pi}\int_0^\pi e^{\kappa\cos x}\,dx .$$

**The problem.** $I_0$ grows like $e^\kappa/\sqrt{2\pi\kappa}$ (DLMF 10.40.1). It overflows float64 above
κ = 709.783, and float32 already between κ = 88 and 89, that is at σ ≈ 6°. A trained TCN-P reaches that.

**The fix.** The scaled function $\operatorname{i0e}(\kappa) = e^{-\kappa}I_0(\kappa)$ stays between 0 and 1, so
$\log I_0 = \log\operatorname{i0e}(\kappa) + \kappa$, and the negative log-likelihood is

$$\mathrm{NLL} = -\kappa\cos d + \log 2\pi + \log I_0(\kappa)
= \kappa\,(1 - \cos d) + \log 2\pi + \log\operatorname{i0e}(\kappa),\qquad d = \theta - \hat\theta .$$

The second form reuses $1 - \cos d$ (§3.1), and no term in it is ever large unless the loss itself is.

**Two checks of the asymptotics.**
- $\log\operatorname{i0e}(\kappa) \approx -\tfrac12\log(2\pi\kappa) + 1/(8\kappa)$:
  - at κ = 50 it gives −2.87245, against the exact −2.872424;
  - at κ = 10⁴, −5.524096 both ways.
- For large κ the NLL becomes a Gaussian's, $d^2\kappa/2 + \tfrac12\log(2\pi/\kappa)$, with σ = $1/\sqrt\kappa$. At
  d = 10° and κ = 50 that is −0.2755, against the exact −0.2749 (G5).

**G5, reproduced by your function** (d, then κ):

| d | κ (σ ≈ 1/√κ) | NLL |
|---|---|---|
| 0° | 50 (8.10°) | −1.0345 |
| 10° | 50 | −0.2749 |
| 10° | 5 (25.62°) | 0.2185 |
| 30° | 50 | 5.6642 |
| 0.5° | 10⁴ (0.57°) | −3.3054 |

### 3.3 What the NLL teaches κ: calibration is built in

**The gradient.** With $A(\kappa) = I_1(\kappa)/I_0(\kappa)$, the mean resultant length
(`mesqsim.conventions.vm_mean_resultant`), $\frac{d}{d\kappa}\log I_0(\kappa) = A(\kappa)$, so

$$\frac{\partial\,\mathrm{NLL}}{\partial\kappa} = A(\kappa) - \cos d,\qquad
\frac{\partial\,\mathrm{NLL}}{\partial\log\kappa} = \kappa\,\big(A(\kappa) - \cos d\big).$$

**The optimum.** Averaged over cells, the gradient is zero where

$$A(\hat\kappa) = \mathbb{E}[\cos d].$$

The maximum-likelihood κ matches the mean resultant length of the errors (Mardia & Jupp 2000, on point estimation): a network
trained on the NLL is calibrated where it can be.
- **Measured.** For 200,000 errors drawn from a von Mises with κ = 5, the mean of cos d is 0.8927.
  - Inverting A gives κ̂ = 4.969, and the NLL's minimum on a grid sits at 4.966.
  - The exact $A(5)$ is 0.8934.

### 3.4 Why the mean must be learned first

**The gradient on the mean.** The NLL's gradient with respect to the direction is κ times the cos loss's:
$\partial\,\mathrm{NLL}/\partial\hat\theta = \kappa\sin(\hat\theta - \theta)$.
- **Measured.** With $(c, s) = (1, 0)$ and θ = 1 rad, the gradient with respect to $s$ is −8.41471 at κ = 10 and
  −0.00841 at κ = 0.01.

**The collapse.**
- While the mean is wrong, $\mathbb{E}[\cos d] \approx 0$, so §3.3 sends κ̂ to 0, and with it the mean's gradient.
- For uniform errors, the NLL at κ = 10⁻³, 0.1, 1 and 10 is 1.8379, 1.8404, 2.0741 and 9.7838. Its floor is
  log 2π = 1.8379, reached at κ → 0.
- That floor is what an untrained network finds first. Hence `cos_loss` for the first 2 epochs (Lesson 7), then the
  NLL. Kendall & Gal (2017) describe the same mechanism for Gaussian heads as learned loss attenuation.
- Measured, that recipe needs one more thing for TCN-P: a softly bounded log κ
  ([Lesson 7 §3.2](LESSON_7_THE_TRAINING_LOOP.md)). Unbounded, its log κ drifts while only the cos loss trains, and
  the first NLL steps turn it into NaN.

### 3.5 The numbers to beat, on real windows

**Window 80 of `val_KIT_12_v0`** (steps 25,600–26,176; 3,168 scored cells):

| prediction | cos loss | NLL | note |
|---|---|---|---|
| θ̂ = 0 everywhere | 0.9617 | 1.8364 | median error 77.61°; the best constant κ is 0.0767 |
| TCN-P, untrained (seed 0) | 1.0744 | 2.1133 | log κ̂ from −0.473 to 0.385 |
| TCN-EVF, untrained (seed 0) | 0.9513 | 17.4878 | log κ̂ from 2.127 to 3.340: confident and wrong, because κ̂ = \|h\| starts large (Lesson 4–5 §4.6) |

**The 1,000 fixed validation windows of Lesson 7** (74 sessions, 3,932,809 cells), with θ̂ = 0:
- the cos loss is 1.0293, and the mean of cos θ is −0.0293;
- the median error is 90.76°;
- the best constant κ is 0, with NLL = log 2π = 1.8379.

So a validation cos loss below 1.0293, and an NLL below 1.8379, is the first sign that a model has learned anything.

**Mitchell 2007**, for the frame: *Parameter Estimation* (p. 133) for maximum likelihood, and *Bayesian Inference*
(p. 115) for what κ means as a belief (Lesson 4–5 §3.8).

---

## 4. The build, function by function

**Study first:**
- Shervine Amidi's *Probabilities and Statistics* refresher (CS 229);
- Beyer et al. 2015;
- Prokudin et al. 2018;
- the PyTorch docs for `torch.special.i0e`, `torch.nn.functional.normalize` and boolean indexing.

Full references are in §10.

### 4.0 The module's skeleton

```python
"""The losses of TCN-P and TCN-EVF (docs/step_3/step3_simulation_explanation/LESSON_6_THE_LOSSES.md).

Shapes follow the kit: ``cos_sin`` (N, T, 2) raw, ``log_kappa`` (N, T, 1), ``theta`` (N, T) in radians, ``mask``
(N, T) bool. Each loss is the mean over the True entries of ``mask``; masked-out cells never enter the arithmetic.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["EPS", "LOG_2PI", "split_output", "one_minus_cos", "cos_loss", "von_mises_nll"]

EPS = 1e-8
"""The smallest norm of (c, s) that ``F.normalize`` divides by (assumption): below it the output has no direction."""
LOG_2PI = math.log(2.0 * math.pi)
```

---

### 4.1 `split_output`: from the network's layout to the loss's

**1. What it must do.** It takes `out` (N, 3, T) and returns `cos_sin` (N, T, 2) and `log_kappa` (N, T, 1), as views
with no copy. Channel 0 is c, 1 is s and 2 is log κ, for both networks.

**2. Where it sits.**
`train.batch_loss, evaluate → split_output → cos_loss / von_mises_nll`. Lesson 8's wrapper uses it too.

**3. The mental image.** The network writes channels as rows and time as columns; the loss wants, for every cell
(sequence, step), the little vector (c, s). Transposing turns the sheet sideways.

**4. The mathematics.** None; this is all shape. `out[:, :2]` is (N, 2, T), and `.transpose(1, 2)` makes it
(N, T, 2) by swapping strides. Nothing moves in memory.

**5. Notebook questions.**
1. Why is `out[:, 2:3]` (N, 1, T) but `out[:, 2]` (N, T)?
2. After the transpose, why does `.view(-1, 2)` fail but `.reshape(-1, 2)` work?
3. Which element of `out` is `cos_sin[n, t, 1]`?

**6. Pseudocode** for `out` (480, 3, 576):
```text
1  cos_sin   ← out[:, 0:2] with axes 1 and 2 swapped     # (480, 576, 2), a view
2  log_kappa ← out[:, 2:3] with axes 1 and 2 swapped     # (480, 576, 1), a view
```

**7. Probes.**
```python
>>> out = torch.randn(4, 3, 5); cs = out[:, :2].transpose(1, 2)
>>> tuple(cs.shape), cs.is_contiguous(), cs.data_ptr() == out.data_ptr()
((4, 5, 2), False, True)
>>> cs.view(-1, 2)
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
>>> cos_loss(out[:, :2], torch.zeros(4, 5), torch.ones(4, 5, dtype=torch.bool))    # forgot the transpose
IndexError: The shape of the mask [4, 5] at index 1 does not match the shape of the indexed tensor [4, 2, 5] at index 1
```

**8. Write it:**
```python
def split_output(out: Tensor) -> tuple[Tensor, Tensor]:
    """The network's (N, 3, T) -> ``cos_sin`` (N, T, 2) and ``log_kappa`` (N, T, 1), as views."""
```

**9. Check.** Save this as `check_split.py` at the repository root and run `python check_split.py`:
```python
"""Lesson 6, function 1: split_output. Run from the repository root: python check_split.py"""
import torch

from mesqsim.learn.loss import split_output

out = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)          # (N, 3, T) = (2, 3, 4)
cos_sin, log_kappa = split_output(out)
print(tuple(cos_sin.shape), tuple(log_kappa.shape))                       # 1: the kit's shapes
print(cos_sin[1, 2].tolist(), log_kappa[1, 2].tolist())                   # 2: sequence 1, step 2
print(cos_sin.data_ptr() == out.data_ptr(), cos_sin.is_contiguous())      # 3: a view, not a copy
```

Expected:
```text
(2, 4, 2) (2, 4, 1)
[14.0, 18.0] [22.0]
True False
```

<details>
<summary><b>THE BACK</b>: open only after you have tried</summary>

**10. Answers.**
1. A slice keeps the axis; an integer index removes it.
2. `view` needs a stride pattern that the transposed tensor does not have. `reshape` copies when it must.
3. `out[n, 1, t]`.

**11. Hints.**
1. Two slices.
2. `.transpose(1, 2)` on each.
3. Return a tuple.

**12. Reference.**
```python
def split_output(out: Tensor) -> tuple[Tensor, Tensor]:
    """The network's (N, 3, T) -> ``cos_sin`` (N, T, 2) and ``log_kappa`` (N, T, 1), as views."""
    return out[:, :2].transpose(1, 2), out[:, 2:3].transpose(1, 2)
```

**13. Line by line.**

| piece | why | the pitfall |
|---|---|---|
| `out[:, :2]` | channels 0 and 1, the axis kept | `out[:, 0:1]` gives c alone |
| `out[:, 2:3]` | keeps a size-1 last axis after the transpose, as the kit's `log_kappa` (N, T, 1) has | `out[:, 2]` gives (N, T); the NLL still runs, because `squeeze(-1)` does nothing on an axis that is not 1, but the shape no longer says what it is |
| `.transpose(1, 2)` | a view: free, and gradients flow through it | `.permute(0, 2, 1)` is the same. `.T` reverses all three axes, (N, 3, T) → (T, 3, N), with *UserWarning: The use of x.T on tensors of dimension other than 2 to reverse their shape is deprecated* |
| one function for both outputs | the trainer, the evaluator and the wrapper split the same way, from one place | three hand-written slicings drift apart |

**14. Master it.**
1. Add `assert out.shape[1] == 3, out.shape` and explain why an assertion here beats a wrong loss later.
2. Write `merge_output(cos_sin, log_kappa)`, the inverse, and test that `merge_output(*split_output(out))` equals
   `out`.

Next: compare one (c, s) with one θ.
</details>

---

### 4.2 `one_minus_cos`: the distance on the circle

**1. What it must do.** It takes `cos_sin` (..., 2) raw and `theta` (...) in radians, with any leading shape, and
returns 1 − cos(θ − θ̂) with that shape: a value in [0, 2] and the dtype of the inputs. It must not assume unit
length, and it must not produce NaN for (0, 0).

**2. Where it sits.**
`cos_loss, von_mises_nll → one_minus_cos → F.normalize`.

**3. The mental image.** Two arrows from the centre of a unit circle: one where the network points, one where the
truth is. Their tips are a chord apart, and the loss is half the chord's square.

**4. The mathematics.** §3.1:
- $u = (c, s)/\max(\lVert(c, s)\rVert, \varepsilon)$, and $t = (\cos\theta, \sin\theta)$;
- the loss is $\tfrac12\lVert u - t\rVert^2$.

Worked examples:
- **Scaled.** (c, s) = (3 cos 1, 3 sin 1) against θ = 1 rad gives 0: the length is ignored.
- **Opposite.** (1, 0) against θ = π gives 2.
- **Off by 90°.** (0, 1) against θ = −2 rad: d = −2 − π/2, and 1 − cos d = 1.909297.
- **No direction.** For (0, 0), $u$ is (0, 0) and the loss is $\tfrac12\lVert t\rVert^2$ = 0.5, with no NaN.
  - In the data, 727 of the 37,188,472 valid validation cells come before the phone's first message. There TCN-EVF
    outputs exactly (0, 0), and no gradient reaches its weights (§12).

**5. Notebook questions.**
1. Prove $\tfrac12\lVert u - t\rVert^2 = 1 - u\cdot t$ for unit vectors.
2. Why is `F.normalize(v, eps)` exact for $\lVert v\rVert > \varepsilon$, while $v/(\lVert v\rVert + \varepsilon)$ is
   not?
3. What is the loss's value for d = 90°?
4. Where is its gradient zero?

**6. Pseudocode**, for `cos_sin` (M, 2) and `theta` (M,):
```text
1  u ← cos_sin / max(|cos_sin|, ε) along the last axis      # (M, 2), unit unless (0, 0)
2  t ← stack(cos θ, sin θ) on a new last axis               # (M, 2)
3  return ½ · sum over the last axis of (u − t)²            # (M,)
```

**7. Probes.**
```python
>>> import torch.nn.functional as F
>>> F.normalize(torch.tensor([3.0, 4.0]), dim=-1).tolist(), F.normalize(torch.zeros(2), dim=-1).tolist()
([0.6000000238418579, 0.800000011920929], [0.0, 0.0])
>>> one_minus_cos(torch.tensor([[[3.0, 4.0]]]), torch.tensor([[math.atan2(4, 3)]])).item()   # length ignored
0.0
>>> d = torch.tensor(1e-3); u = torch.tensor([1.0, 0.0]); t = torch.stack((torch.cos(d), torch.sin(d)))
>>> f"{(1 - (u * t).sum()).item():.6e}", f"{(0.5 * (u - t).pow(2).sum()).item():.6e}"   # float32; truth 5.000000e-07
('4.768372e-07', '5.000001e-07')
```

The `+ ε` bias, in float64, on G5's last row (d = 0.5°, κ = 10⁴): $v/(\lVert v\rVert + 10^{-8})$ gives −3.3053;
`F.normalize` gives −3.3054, the exact value (−3.3054498).

**8. Write it:**
```python
def one_minus_cos(cos_sin: Tensor, theta: Tensor) -> Tensor:
    """1 - cos(theta - theta_hat) for ``cos_sin`` (..., 2) and ``theta`` (...), as half the squared chord between the
    unit vectors: exact in float32 even for small errors."""
```

**9. Check** (`check_one_minus_cos.py`):
```python
"""Lesson 6, function 2: one_minus_cos."""
import math

import torch

from mesqsim.learn.loss import one_minus_cos

cs = torch.tensor([[1.0, 0.0], [3 * math.cos(1.0), 3 * math.sin(1.0)], [1.0, 0.0], [0.0, 1.0]])
theta = torch.tensor([0.0, 1.0, math.pi, -2.0])
print([round(v, 6) for v in one_minus_cos(cs, theta).tolist()])                   # 1: right, scaled, opposite, any
print(f"{one_minus_cos(torch.tensor([1.0, 0.0]), torch.tensor(1e-3)).item():.6e}")  # 2: float32, d = 1e-3 rad
print(one_minus_cos(torch.zeros(2), torch.tensor(0.7)).item())                    # 3: no direction, no NaN
```

Expected:
```text
[0.0, 0.0, 2.0, 1.909297]
5.000001e-07
0.5
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. $\lVert u - t\rVert^2 = \lVert u\rVert^2 + \lVert t\rVert^2 - 2u\cdot t = 2 - 2u\cdot t$.
2. It divides by $\max(\lVert v\rVert, \varepsilon)$, which is the norm itself whenever the norm exceeds ε. Adding ε
   changes every division a little, which shifts the NLL by about κ·ε.
3. 1.
4. At d = 0 (the minimum) and d = π (a saddle): the gradient's magnitude is $\lvert\sin d\rvert$ (§3.1).

**11. Hints.**
1. `F.normalize(cos_sin, dim=-1, eps=EPS)`.
2. `torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)`.
3. `0.5 * (u - t).square().sum(-1)`.

**12. Reference.**
```python
def one_minus_cos(cos_sin: Tensor, theta: Tensor) -> Tensor:
    """1 - cos(theta - theta_hat) for ``cos_sin`` (..., 2) and ``theta`` (...), as half the squared chord between the
    unit vectors: exact in float32 even for small errors."""
    u = F.normalize(cos_sin, dim=-1, eps=EPS)
    t = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    return 0.5 * (u - t).square().sum(-1)
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| `F.normalize(cos_sin, dim=-1, eps=EPS)` | exact unit vectors, (0, 0) safe | `cos_sin / cos_sin.norm(...)`: NaN at (0, 0). Adding `+ EPS`: biases the NLL by κ·ε |
| `torch.stack(..., dim=-1)` | builds t with the same trailing axis as u, and works for any leading shape | `torch.cat` on 1-D tensors joins them end to end: a (2M,) vector, and a shape error later |
| `(u - t).square().sum(-1)` | the chord, exact in float32 | `1 - (u * t).sum(-1)`: 5 % off at d = 10⁻³ rad in float32 (probe 3) |
| `0.5 *` | so that the value equals 1 − cos d | forgetting it doubles the loss. The kit's test catches it: 0.244834 against 0.122417 |
| radians in | `theta` comes from the loader in radians | passing 30 for 30°: 30° as radians is 0.0, and 30 as degrees gives 1.36043, silently |

**14. Master it.**
1. Write `angle_error_rad(cos_sin, theta)` = 2 asin(½‖u − t‖), the absolute angular error without any wrap, and
   check it against `mesqsim.conventions.wrap_rad` on 1,000 random angles.
2. Plot the loss and its gradient against d on [−π, π], and mark where the gradient vanishes.

Next: average it over the scored cells.
</details>

---

### 4.3 `cos_loss`: the mean over the scored cells

**1. What it must do.** It takes `cos_sin` (N, T, 2), `theta` (N, T) and `mask` (N, T) bool, and returns a 0-d tensor:
the mean of `one_minus_cos` over the True cells, or 0 when there is none. Unscored cells never enter the
arithmetic, so no value of theirs (not even NaN) and no gradient of theirs can matter.

**2. Where it sits.**
`train.batch_loss, evaluate → cos_loss → one_minus_cos`.

**3. The mental image.** A sieve. The mask lets through only the scored cells (the last 320 steps of each window,
where ε is valid), and the loss is computed on what passed. Nothing is computed on what did not.

**4. The mathematics.**
$$\mathcal{L}_{\cos} = \frac{1}{\max(1, \lvert\mathcal{M}\rvert)}\sum_{(n,t)\in\mathcal{M}}
\big(1 - \cos(\theta_{nt} - \hat\theta_{nt})\big),\qquad \mathcal{M} = \{(n, t) : \texttt{mask}_{nt}\}.$$

**Why masking by multiplication is not enough.** It computes every cell, then zeroes the unscored ones:
- in the forward pass, NaN · 0 = NaN, so one NaN anywhere poisons the loss;
- in the backward pass, the gradient of an unscored cell is 0 × (its local derivative), and 0 × ∞ = NaN.

Selecting first ($x[\texttt{mask}]$) never computes those cells at all. It was also faster: 7.4 ms against 10.6 ms,
forward and backward, for a real batch's shape (480, 576) on the GPU.

**Worked, on real data.** For window 80 of `val_KIT_12_v0` with θ̂ = 0, the masked mean is 0.9617. A plain `.mean()`
over all cells gives 0.7299: the warm-up and the invalid cells pull it down.

**5. Notebook questions.**
1. What does `cos_sin[mask]` return, for `cos_sin` (N, T, 2) and `mask` (N, T)?
2. Why `mask.sum().clamp(min=1)` and not `mask.sum()`?
3. A batch has 3,168 scored cells, the next one has 30. Should Lesson 7's validation average their two losses?
4. Why does the gradient of an unscored cell come out exactly 0?

**6. Pseudocode**, for a batch (480, 576):
```text
1  M ← number of True cells                                  # 3,168 for window 80; about 100,000 per batch
2  values ← one_minus_cos(cos_sin[mask], theta[mask])         # (M,): only the scored cells
3  return sum(values) / max(M, 1)                             # 0-d, the inputs' dtype
```

**7. Probes.**
```python
>>> v = torch.tensor([[1.0, float("nan"), 3.0]]); m = torch.tensor([[True, False, True]])
>>> ((v * m).sum() / m.sum()).item(), v[m].mean().item()          # masking by multiplication, then by selection
(nan, 2.0)
>>> cos_loss(cs, theta, m.float())                                # a float mask
IndexError: tensors used as indices must be long, int, byte or bool tensors
>>> torch.zeros(0).sum().item(), torch.zeros(0).mean().item()     # why the clamp: an empty mean is NaN
(0.0, nan)
```

**The masked gradient.** Line 4 of §4.4's check has an infinite κ in an unscored cell. Masking with `torch.where`
gives that cell the gradient NaN; selecting first gives it 0.0.

**8. Write it:**
```python
def cos_loss(cos_sin: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
    """Mean of 1 - cos(theta - theta_hat) over the mask: 0 when right, 2 when opposite."""
```

**9. Check** (`check_cos_loss.py`), then `python -m pytest tests/test_model_kit.py -k cos_loss`:
```python
"""Lesson 6, function 3: cos_loss."""
import math

import torch

from mesqsim.learn.loss import cos_loss

theta = torch.tensor([[0.0, 1.0, -2.0]])
cs = torch.stack([torch.cos(theta + 0.5), torch.sin(theta + 0.5)], dim=-1)        # every estimate 0.5 rad off
print(round(cos_loss(cs, theta, torch.ones(1, 3, dtype=torch.bool)).item(), 6), round(1 - math.cos(0.5), 6))  # 1
m = torch.tensor([[True, False, True]])
bad = cs.clone()
bad[0, 1] = float("nan")
print(round(cos_loss(bad, theta, m).item(), 6))                                    # 2: a masked NaN never enters
print(cos_loss(cs, theta, torch.zeros(1, 3, dtype=torch.bool)).item())            # 3: nothing scored
x = cs.clone().requires_grad_(True)
cos_loss(x, theta, m).backward()
print(x.grad[0, 1].tolist(), round(x.grad[0, 0].norm().item(), 6))                # 4: no gradient into masked cells
```

Expected:
```text
0.122417 0.122417
0.122417
0.0
[0.0, 0.0] 0.239713
```

Line 4's 0.239713 is sin(0.5)/2: the gradient of one cell's loss, $\lvert\sin d\rvert$, shared between the two scored
cells.

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. (M, 2): the boolean mask indexes the two leading axes and keeps the last.
2. With no True cell, the sum is 0 and 0/0 is NaN; the clamp returns 0 instead.
3. No: weight each batch's loss by its cells (Lesson 7's `evaluate`). The plain average weights 30 cells like 3,168.
4. Selection's backward scatters the gradient into the selected cells only, so the rest receive 0, and no local
   derivative of theirs was ever computed.

**11. Hints.**
1. `one_minus_cos(cos_sin[mask], theta[mask])`.
2. `.sum() / mask.sum().clamp(min=1)`.
3. Keep it one line.

**12. Reference.**
```python
def cos_loss(cos_sin: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
    """Mean of 1 - cos(theta - theta_hat) over the mask: 0 when right, 2 when opposite."""
    return one_minus_cos(cos_sin[mask], theta[mask]).sum() / mask.sum().clamp(min=1)
```

**13. Line by line.**

| piece | why | the pitfall |
|---|---|---|
| `cos_sin[mask]`, `theta[mask]` | select first: unscored cells are never computed | `(loss * mask).sum()`: NaN from one unscored cell (probe 1) |
| `.sum() / mask.sum().clamp(min=1)` | the mean over the scored cells; 0 when there is none | `.mean()` over all cells: 0.7299 against 0.9617 on window 80. `values.mean()` on an empty selection: NaN |
| int64 denominator | a float tensor divided by an int64 tensor stays float, of the numerator's dtype | `float(mask.sum())` copies the count to Python, which waits for the GPU; it is not needed |
| one line | the function is the formula of §4.3 | — |

**14. Master it.**
1. Write the `torch.where` version, then reproduce the NaN gradient of §4.4's check line 4 with it. Explain in one
   sentence why selection avoids it.
2. On window 80 of `val_KIT_12_v0`, compute the masked and the plain mean for θ̂ = 0 (0.9617 and 0.7299). Then
   compute how many cells each counts: 3,168, against all 15 × 576 = 8,640.

Next: the same sieve, with a confidence.
</details>

---

### 4.4 `von_mises_nll`: the loss with a confidence

**1. What it must do.** It takes `cos_sin` (N, T, 2), `log_kappa` (N, T, 1), `theta` (N, T) and `mask` (N, T), and
returns the mean over the True cells of $\kappa(1 - \cos d) + \log 2\pi + \log\operatorname{i0e}(\kappa)$ with
κ = exp(log κ). It must be finite for κ up to 10⁷ in float64 and match SciPy to 10⁻⁴ relative (the kit), keep the
dtype, and never clamp.

**2. Where it sits.**
`train.batch_loss (after cos_epochs), evaluate → von_mises_nll → one_minus_cos, torch.special.i0e`.

**3. The mental image.** A bet with odds. The network names an angle and how much it stakes on it (κ).
- Right and confident pays well: the NLL is negative.
- Wrong and confident costs a lot: κ(1 − cos d) grows with the stake.
- "I don't know" (κ → 0) costs log 2π everywhere, never more.

**4. The mathematics.** §3.2–§3.4.
- **Its gradient with respect to log κ** is κ(A(κ) − cos d).
- **At κ = 1 and d = 0:** the NLL is 0 + 1.8379 + log i0e(1) = 1.0738, and the gradient is 1 · (0.4464 − 1) =
  −0.5536, as check line 4 prints.

**5. Notebook questions.**
1. Derive the second form of the NLL from the first, with $I_0 = e^\kappa\,\mathrm{i0e}$.
2. Show that the NLL is minimised at $A(\hat\kappa) = \mathbb{E}\cos d$.
3. Why does a network trained on the NLL from the start learn κ → 0?
4. At which κ does a naive `torch.special.i0(kappa).log()` overflow in float32?

**6. Pseudocode**, for a batch (480, 576):
```text
1  κ ← exp(log_kappa[mask]) with its last axis dropped                 # (M,)
2  nll ← κ · one_minus_cos(cos_sin[mask], theta[mask]) + log 2π + log i0e(κ)   # (M,)
3  return sum(nll) / max(M, 1)                                          # 0-d
```

**7. Probes.**
```python
>>> torch.special.i0(torch.tensor(1e4, dtype=torch.float64)).log().item()     # the naive formula
inf
>>> (torch.log(torch.special.i0e(torch.tensor(1e4, dtype=torch.float64))) + 1e4).item()   # log I0 = log i0e + κ
9994.475903781433
>>> [torch.special.i0(torch.tensor(v)).item() for v in (88.0, 89.0)]          # float32 overflows at κ ≈ 89
[7.034019512534214e+36, inf]
>>> torch.tensor(200.0).exp().item(), torch.tensor(200.0, dtype=torch.float64).exp().item()
(inf, 7.225973768125749e+86)
```

**8. Write it:**
```python
def von_mises_nll(cos_sin: Tensor, log_kappa: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
    """Mean von Mises negative log-likelihood over the mask, kappa = exp(log_kappa), never clamped here:
    -kappa cos d + log 2 pi + log I0(kappa) = kappa (1 - cos d) + log 2 pi + log i0e(kappa), with no overflow."""
```

**9. Check** (`check_vm_nll.py`), then `python -m pytest tests/test_model_kit.py -k "nll or loss"`, which should
report `3 passed`:
```python
"""Lesson 6, function 4: von_mises_nll."""
import math

import torch

from mesqsim.learn.loss import von_mises_nll


def nll(d_deg, kappa, dtype=torch.float64):
    cs = torch.tensor([[[1.0, 0.0]]], dtype=dtype)
    theta = torch.tensor([[math.radians(d_deg)]], dtype=dtype)
    log_kappa = torch.tensor([[[math.log(kappa)]]], dtype=dtype)
    return von_mises_nll(cs, log_kappa, theta, torch.ones(1, 1, dtype=torch.bool)).item()


print([round(nll(d, k), 4) for d, k in ((0, 50), (10, 50), (10, 5), (30, 50), (0.5, 1e4))])  # 1: G5
print(round(nll(30, 1e-9), 4), round(math.log(2 * math.pi), 4))                     # 2: kappa -> 0 is uniform
print(round(nll(math.degrees(1e-3), 1e5, torch.float32), 4), round(nll(math.degrees(1e-3), 1e5), 4))  # 3: float32
lk = torch.tensor([[[0.0], [200.0]]], requires_grad=True)
loss = von_mises_nll(torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), lk, torch.zeros(1, 2), torch.tensor([[True, False]]))
loss.backward()
print(round(loss.item(), 4), lk.grad.flatten().tolist())                           # 4: kappa = inf, masked: no NaN
```

Expected:
```text
[-1.0345, -0.2749, 0.2185, 5.6642, -3.3054]
1.8379 1.8379
-4.7875 -4.7875
1.0738 [-0.5536100268363953, 0.0]
```

What each line proves:
1. the formula, against G5;
2. the uniform limit;
3. float32 at κ = 10⁵ matches float64, thanks to the chord;
4. an infinite κ in an unscored cell (log κ = 200 in float32) neither changes the loss nor sends NaN into the
   gradient.

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. $\log I_0 = \kappa + \log\mathrm{i0e}$, so $-\kappa\cos d + \kappa = \kappa(1 - \cos d)$.
2. §3.3: the mean of $A(\kappa) - \cos d$ is zero there, and the NLL is convex in κ.
3. While the mean is wrong, $\mathbb{E}\cos d \approx 0$, so $\hat\kappa \to 0$, and the mean's gradient (∝ κ)
   vanishes with it (§3.4).
4. Between 88 and 89 (probe 3): σ ≈ 6°.

**11. Hints.**
1. `kappa = log_kappa[mask].squeeze(-1).exp()`.
2. Reuse `one_minus_cos` on the selected cells.
3. `torch.log(torch.special.i0e(kappa))`, then the same mean as `cos_loss`.

**12. Reference.**
```python
def von_mises_nll(cos_sin: Tensor, log_kappa: Tensor, theta: Tensor, mask: Tensor) -> Tensor:
    """Mean von Mises negative log-likelihood over the mask, kappa = exp(log_kappa), never clamped here:
    -kappa cos d + log 2 pi + log I0(kappa) = kappa (1 - cos d) + log 2 pi + log i0e(kappa), with no overflow."""
    kappa = log_kappa[mask].squeeze(-1).exp()                                       # (M,)
    nll = kappa * one_minus_cos(cos_sin[mask], theta[mask]) + LOG_2PI + torch.log(torch.special.i0e(kappa))
    return nll.sum() / mask.sum().clamp(min=1)
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| `log_kappa[mask]` before `.exp()` | an unscored cell's exp is never computed, so its ∞ cannot become NaN | `exp()` on the whole tensor, then masking: NaN gradient (check line 4 with `torch.where`) |
| `.squeeze(-1)` | (M, 1) → (M,), to match `one_minus_cos`'s (M,) | a missing squeeze broadcasts (M, 1) against (M,) into (M, M): `(torch.ones(5, 1) * torch.ones(5)).shape` is (5, 5). For a real batch's M ≈ 100,000 that is 10¹⁰ cells |
| `kappa * one_minus_cos(...)` | the chord form: exact in float32 (check line 3) | `-kappa * cos d + kappa`: in float32 at κ = 10⁵, the spacing of floats near 10⁵ is 0.0078, and that much is lost |
| `torch.special.i0e` | scaled, so no overflow; it has a gradient, and runs on the GPU (checked on `mps`) | `torch.special.i0`: ∞ above κ ≈ 89 in float32 (probe 3) |
| `LOG_2PI` constant | a Python float computed once, added as a scalar, so the tensor's dtype is kept | — |
| no clamp | the network owns the range; the kit tests κ = 10⁷ | `log_kappa.clamp(-5, 12)` here: the kit fails at κ = 10⁵ and 10⁷ |

**14. Master it.**
1. **Calibration, measured.** Draw 200,000 errors from a von Mises with κ = 5 (`scipy.stats.vonmises`). Minimise
   your NLL over one scalar log κ with Adam, and check that you land near κ̂ = 4.969 (A⁻¹ of the mean cos, 0.8927).
2. **The collapse, measured.** Train a 1-parameter "network" (one θ̂ and one log κ, both learnable) on errors from
   a von Mises with κ = 5 centred at 2 rad, starting from θ̂ = 0, once with the NLL from the start and once with 50
   cos steps first. Plot log κ and θ̂ against the steps.

Next: Lesson 7 puts both losses in the training loop.
</details>

---

## 5. The tests you write yourself

**The loss test.** Put these in `tests/test_losses.py`. They need no data, and they skip until `loss.py` exists.

```python
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
loss = pytest.importorskip("mesqsim.learn.loss")


def test_an_infinite_kappa_in_an_unscored_cell_changes_nothing():
    lk = torch.tensor([[[0.0], [200.0]]], requires_grad=True)
    cs = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    out = loss.von_mises_nll(cs, lk, torch.zeros(1, 2), torch.tensor([[True, False]]))
    out.backward()
    assert torch.isfinite(out) and torch.isfinite(lk.grad).all()


def test_float32_is_exact_for_small_errors():
    got = loss.one_minus_cos(torch.tensor([1.0, 0.0]), torch.tensor(1e-3)).item()
    assert abs(got - (1 - math.cos(1e-3))) < 1e-12


def test_the_best_kappa_is_calibrated():
    from scipy.stats import vonmises

    d = torch.tensor(vonmises.rvs(5.0, size=50_000, random_state=np.random.default_rng(0)))
    cs = torch.tensor([[1.0, 0.0]], dtype=torch.float64).expand(len(d), 2)[None]
    mask = torch.ones(1, len(d), dtype=torch.bool)
    grid = torch.linspace(math.log(2.0), math.log(12.0), 401, dtype=torch.float64)
    nll = [loss.von_mises_nll(cs, torch.full((1, len(d), 1), float(g), dtype=torch.float64), d[None], mask).item()
           for g in grid]
    assert abs(math.exp(grid[int(np.argmin(nll))]) - 5.0) < 0.15
```

**More tests to write:**
1. `cos_loss` and `von_mises_nll` keep float64.
2. Both return 0 for an empty mask.
3. Both are unchanged when (c, s) is scaled by 3.

## 6. Conventions and style

- **Shapes in the docstring.** Every function says which axes it expects; the loss is the one place where (N, T, 2)
  and (N, 3, T) meet.
- **Radians.** Degrees only in prints and reports.
- **One formula, one function.** `one_minus_cos` is written once and used by both losses, and Lesson 7's evaluator
  calls the losses rather than its own copies.
- **Named constants with reasons:** `EPS`, `LOG_2PI`.
- **Pure functions.** No state, no device or dtype of their own, so they run on the CPU, on `mps` and in float64.
- **ruff with line length 120**, hand-formatted; never `ruff format`.

## 7. Usual mistakes

| what you see | the cause | the fix |
|---|---|---|
| the loss is NaN from the first step | `(loss * mask)` with a NaN or ∞ in an unscored cell | select first: `x[mask]` |
| the weights turn NaN one step after a finite loss | the gradient of an unscored cell is 0 × ∞ | select before `exp()` |
| the NLL is ∞ once training gets good | `torch.special.i0` overflows above κ ≈ 89 in float32 | `log i0e(κ) + κ`, or the κ(1 − cos d) form |
| `IndexError: The shape of the mask [4, 5] at index 1 does not match ...` | the network's (N, 3, T) given directly | `split_output` |
| κ̂ collapses to e⁻⁵ and the mean stops improving | the NLL from the first epoch | `cos_loss` for 2 epochs first (Lesson 7) |
| the kit's NLL test fails only at κ = 10⁵ and 10⁷ | a clamp of log κ in the loss | clamp in the network only |
| the loss is ~1.36 where it should be 0 | θ in degrees | radians from the loader; never convert inside |

## 8. Self-check

1. **Why does a network that outputs (3, 4) for θ = atan2(4, 3) have zero loss?** Both losses normalise (c, s); only
   the direction counts.
2. **What is the best NLL a model that knows nothing can get on validation?** log 2π = 1.8379, with κ → 0 (the mean
   cos of θ̂ = 0 is −0.0293 on the 1,000 windows).
3. **Why is κ̂ calibrated by the NLL?** Its optimum is $A(\hat\kappa) = \mathbb{E}\cos d$ (§3.3).
4. **Why is the second form of the NLL better in float32?** It reuses the chord, which is exact for small errors,
   and it never adds −κ cos d to κ.
5. **Why select instead of multiply?** Multiplying computes the unscored cells, and 0 × NaN and 0 × ∞ are NaN, in the
   forward and in the backward pass.

## 9. What is next

**Before you leave:**
- the four check scripts print their expected output;
- `python -m pytest tests/test_model_kit.py -k "nll or loss"` reports `3 passed`;
- ruff is clean.

**Then [LESSON_7_THE_TRAINING_LOOP.md](LESSON_7_THE_TRAINING_LOOP.md):** the two losses in `train`.

## 10. References: watch, read, code

### Watch
- 3Blue1Brown, *But what is the Central Limit Theorem?* (2023) and *Why π is in the normal distribution* (2023):
  <https://www.3blue1brown.com>. Why the Gaussian, and so the large-κ von Mises, has the form it has.
- A. Ng, *Deep Learning Specialization*, Course 1, week 2 (*Logistic Regression Cost Function*): a loss as a
  negative log-likelihood. <https://www.coursera.org/specializations/deep-learning>.
- A. Karpathy, *The spelled-out intro to language modeling: building makemore* (2022), the part on the negative
  log-likelihood: <https://karpathy.ai/zero-to-hero.html>.

### Read
- K. V. Mardia, P. E. Jupp (2000). *Directional Statistics*. Wiley. The chapters on basic models (the von Mises
  distribution) and on point estimation (maximum likelihood for κ).
- L. Beyer, A. Hermans, B. Leibe (2015). Biternion nets: Continuous head pose regression from discrete training
  labels. *GCPR 2015*. Predict (cos, sin).
- S. Prokudin, P. Gehler, S. Nowozin (2018). Deep directional statistics: Pose estimation with uncertainty
  quantification. *ECCV 2018*. The von Mises NLL as a network loss.
- A. Kendall, Y. Gal (2017). What uncertainties do we need in Bayesian deep learning for computer vision? *NeurIPS
  2017*. Aleatoric heads, and why they learn to give up.
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger (2017). On calibration of modern neural networks. *ICML 2017*. What
  Lesson 8's reliability table checks.
- C. M. Bishop (2006). *Pattern Recognition and Machine Learning*. Springer. §2.3.8, periodic variables and the von
  Mises distribution.
- I. Goodfellow, Y. Bengio, A. Courville (2016). *Deep Learning*. MIT Press. §5.5, maximum likelihood.
- NIST *Digital Library of Mathematical Functions*, §10.25 (the modified Bessel functions) and §10.40 (their
  asymptotics for large argument): <https://dlmf.nist.gov/10>.
- H. B. Mitchell (2007). *Multi-Sensor Data Fusion: An Introduction*. Springer. *Bayesian Inference* (p. 115) and
  *Parameter Estimation* (p. 133).
- N. J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM. Ch. 1 and 2: cancellation, and
  why the chord is exact where 1 − cos d is not.

### Code
- PyTorch: `torch.special.i0e`, `torch.nn.functional.normalize`, indexing with a boolean mask, and *Autograd
  mechanics* (<https://docs.pytorch.org/docs/stable/>).
- SciPy: `scipy.stats.vonmises` and `scipy.special.i0e`, the kit's references.

## 11. Verification notes

Run on 2026-11-27 with `.venv/bin/python` (torch 2.14.1, Apple M2 Pro), against a scratch reference in a scratch
copy of the package. Nothing was written to `mesqsim/learn/`.

- **The kit.** `-k "nll or loss or overfit"` gave 4 passed (with Lesson 7's scratch `train`). The one warning comes
  from the kit's own `float()` of a tensor that requires grad, at line 132.
- **The check scripts.** The four of §4 printed the outputs shown, and pass ruff.
- **G5.** Reproduced with `F.normalize`. With $v/(\lVert v\rVert + 10^{-8})$, the last row comes out at −3.3053.
- **Float32.** At d = 10⁻³ rad, 1 − u·t gives 4.768372e-07 and the chord 5.000001e-07. At κ = 10⁵, the NLL's truth
  is −4.7875; the chord form gives −4.7875, and the two dot-product forms −4.7891 and −4.7898.
- **Overflow.** float64 $I_0$ overflows above κ = 709.783 (bisection with `scipy.special.i0`); float32 `torch.special.i0`
  is finite at 88 and infinite at 89.
- **Masking.** A NaN in an unscored cell: multiplication gives nan, selection 2.0. An infinite κ in an unscored cell:
  `torch.where` gives the gradient [−0.5536, nan], selection [−0.5536, 0.0]. Timing on `mps` for (480, 576),
  forward and backward, third repetition: 10.6 ms (`where`), 7.4 ms (selection).
- **Calibration.** 200,000 draws from a von Mises with κ = 5 (seed 0): mean cos 0.8927, A⁻¹ 4.969, grid minimum
  4.966.
- **Real windows.**
  - Window 80 of `val_KIT_12_v0` is item 7,162 of the validation `WindowDataset`, with 3,168 cells.
  - The 1,000 windows are `np.sort(np.random.default_rng(0).choice(9400, 1000, replace=False))`, from 74 sessions
    and 3,932,809 cells.
  - The untrained networks used `torch.manual_seed(0)`.
- **The cells with no phone.** 727 of the 37,188,472 valid validation cells have `x_phone` all zero.
  - Untrained TCN-EVF on such input outputs exactly (0, 0), with log κ̂ = −5.
  - The largest weight gradient of its NLL there is 0.0.
