# Lesson 7, built by you: the training loop

Prepared on 2026-11-27 against `main` at `130e391`, with `twin_v1` on this Mac. It expands Lesson 7 of
[LEARN_THE_MODEL.md](../LEARN_THE_MODEL.md) in the format of [LESSON_6_THE_LOSSES.md](LESSON_6_THE_LOSSES.md), and
the folder's [README](README.md) gives the order.

**What it covers.**
- **`mesqsim/learn/train.py`:** four functions, `batch_loss`, `evaluate`, `save_checkpoint` and `train`.
- **One addition to `models.py`:** `soft_clamp` and `PodTCN`, TCN-P with a bounded log κ (§4.0). It turned out to be
  necessary (below).
- **`scripts/train_tcnp.py`:** the launcher, which builds the loaders and runs `train` detached.

**Where the code goes.** The kit imports `mesqsim.learn.train`
([tests/test_model_kit.py:122](../../../tests/test_model_kit.py#L122)). The `train.py` at the repository root is
empty, and nothing imports it.

**What the runs showed, and what it changes.** Every number here comes from short runs on the 1/16 part: 4 epochs,
one seed, validation every 25 batches. It is the lesson's evidence, not a result.
1. **TCN-P's log κ must be bounded, and softly.**
   - The cos loss ignores channel 2, so for two epochs nothing trains it, while the trunk's features keep growing.
     The validation NLL of the raw TCN reached 3.0·10²⁴ at step 25, and 14 steps after the switch to the NLL the
     loss was NaN (step 164).
   - A hard `torch.clamp` to [−5, 12], as the course suggests, has zero gradient outside the range. At the switch it
     cost the direction 12°: the median error went from 40.86° to 52.99°.
   - A tanh bound (§4.0) kept the direction intact (40.86° → 39.56°) and gave the best validation NLL, 1.826.
2. **A recipe I tried and dropped.** I also fitted κ during the cos epochs, on the detached direction.
   - Unbounded, it went NaN at step 41.
   - Bounded, it slowed the direction (a validation cos of 0.5313 against 0.5246 at step 150). Its best validation
     NLL in the NLL phase was 2.399, against 1.826 for the plain recipe.
   - The course's plain recipe stays: the cos loss for 2 epochs, then the NLL. The κ-fit is drill 2 of §4.4.
3. **Two pitfalls of this Mac.**
   - `.double()` on an `mps` tensor raises a `TypeError`.
   - A launcher without `if __name__ == "__main__":` cannot start its data workers.

The reference code in the back is there because your tutoring format asks for it (item 12). It is logged in
`WORKLOG.md` as an exception to CLAUDE.md rule 14.

## How to work through this lesson

```text
read the front ─► notebook questions on paper ─► probes in a REPL ─► write the body (15 min cap)
    ─► run the check script ─► ruff ─► open the back: answers, then hints only if stuck, then compare line by line
```

| step | what | time |
|---|---|---|
| 1 | §1–§3 with a pencil: the loop, AdamW and clipping, the two phases, early stopping | 30 min |
| 2 | §4.0 `soft_clamp`, `PodTCN` (in `models.py`) | 15 min |
| 3 | §4.1 `batch_loss`; §4.2 `evaluate`; §4.3 `save_checkpoint` | 45 min |
| 4 | §4.4 `train`. The kit's overfit test passes | 45 min |
| 5 | §4.5 the launcher; §5 the 1/16 run (3 min), then the 1/4 run | 20 min, then the runs |

---

## 1. The picture

```text
scripts/train_tcnp.py
  WindowDataset(train, part) ─► DataLoader(shuffle, seeded generator, collate, 4 workers) ─► train_loader
  WindowDataset(val) ─► Subset(1,000 fixed windows) ─► DataLoader(no shuffle) ─────────────► val_loader
  PodTCN() or TCNEVF() ─► train(model, train_loader, val_loader, cfg)
                            for each epoch (cos for the first cos_epochs, then nll):
                              for each batch:  batch_loss ─► zero_grad ─► backward ─► clip ─► AdamW step
                              every val_every batches:  evaluate ─► keep the best weights of this phase,
                                                        save_checkpoint, stop after `patience` bad checks
                            restore the best weights ─► history
  history ─► $MESQ_OUTPUT_DIR/models/<name>.json;  weights ─► <name>.pt   (never in git)
```

## 2. The contract

`train(model, train_loader, val_loader, cfg) -> list[dict]` trains `model` in place, restores the best weights of the
last phase, and returns one dict per validation.

| `cfg` key | default | label and source |
|---|---|---|
| `epochs`, `lr`, `seed` | required | the kit passes `{"epochs": 300, "lr": 3e-3, "seed": 0}` |
| `cos_epochs` | `epochs` (the cos loss throughout) | the kit's test trains the mean only; real runs use 2 (assumption, `configs/twin.yaml` comments) |
| `weight_decay` | 0.01 | assumption (Loshchilov & Hutter 2019) |
| `grad_clip_norm` | 1.0 | assumption |
| `val_every`, `patience` | 200, 3 | assumption |
| `device` | `"cpu"` | the tests run on the CPU; real runs pass `"mps"` |
| `save_to` | `None`: nothing written | a path under `$MESQ_OUTPUT_DIR/models/` |
| `verbose` | `False` | one line per validation when True |

**What it must never do.**
- Read a label other than the batch's `theta`.
- Validate in train mode, or with gradients on.
- Write inside the repository (rule 3).
- Touch the test split.
- Depend on anything but `seed` for its randomness: two CPU runs must end bitwise equal (the kit).

## 3. The mathematics

### 3.1 One step: AdamW, and why the gradient is clipped

**The step.** With the gradient $g_t$ and Adam's moment estimates $\hat m_t, \hat v_t$ (Kingma & Ba 2015), AdamW
(Loshchilov & Hutter 2019) updates

$$\theta_{t+1} = \theta_t - \eta\Big(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_t\Big).$$

**Decoupled decay.** The decay $\lambda\theta_t$ is applied outside Adam's normalisation. Adam with `weight_decay`
adds $\lambda\theta$ to the gradient, and the normalisation turns even that tiny gradient into a full step.
- Measured, for one weight of value 1 with a zero gradient, one step at η = 10⁻³ and λ = 0.01:
  - AdamW gives 0.999990;
  - Adam gives 0.999000, a hundred times more decay.

**Clipping by norm** (Pascanu et al. 2013): $g \leftarrow g\cdot\min(1, c/\lVert g\rVert)$ with c = 1.
- It bounds one bad batch's damage.
- `clip_grad_norm_` returns the norm *before* clipping; log it if you suspect spikes.

### 3.2 Two phases, and the bound on log κ

**The phases** (Lesson 6 §3.4): the cos loss for `cos_epochs`, so the mean is learned without κ's attenuation, then
the NLL.

**The problem in phase 1.** The cos loss is blind to channel 2 and to the scale of (c, s), so nothing holds log κ
back. TCN-P's log κ is a free linear readout of 64 ReLU features that grow as the direction is learned.
- Measured, raw TCN(37): the validation NLL was 3.0·10²⁴ at step 25 and 1.4·10¹⁰ at step 150. The first NLL steps
  then multiplied by κ = e^{log κ}, which overflows float32 above log κ ≈ 88.7, and the loss was NaN at step 164.

**The fix is a bound that keeps a gradient.**

$$\operatorname{soft\_clamp}(x; a, b) = m + h\tanh\!\Big(\frac{x - m}{h}\Big),\qquad m = \tfrac{a+b}{2},\; h = \tfrac{b-a}{2}.$$

- Its slope is 1 at the middle and $\operatorname{sech}^2$ elsewhere: 0.420 at the edges −5 and 12, 0.079 at 20,
  7.5·10⁻⁴ at 40. In float32 it reaches exactly 0 only beyond raw values of 77.15 or −70.15, where tanh rounds to ±1.
- A hard clamp has slope 0 everywhere outside [a, b], so a cell that drifted past 12 receives no signal from the NLL
  at all.

**The three heads, measured** (1/16 part, seed 0, plain recipe, the switch at step 150):

| head | at step 150 (cos phase) | at step 175 (first NLL check) | best validation NLL |
|---|---|---|---|
| raw (`TCN(37)`) | cos 0.5246, median 40.86°, NLL 1.4·10¹⁰ | NaN at step 164 | — |
| `torch.clamp(-5, 12)` | the same direction, NLL 8.64 | train loss 69.79; cos 0.6236, median 52.99° | 2.033 (step 200) |
| `soft_clamp(-5, 12)` (`PodTCN`) | the same direction, NLL 6.00 | train loss 10.89; cos 0.5142, median 39.56° | **1.826** (step 175) |

**Why TCN-EVF needs no change.** Its log κ is log s + log|h|, tied to the evidence it sums, not a free readout. Its
validation NLL in phase 1 stayed between 16.45 and 24.09, and fell to 2.093 at the first NLL check.

### 3.3 Validation, the best weights and early stopping

**The validation set** is 1,000 windows, `np.sort(np.random.default_rng(0).choice(9400, 1000, replace=False))`: 74
sessions and 3,932,809 scored cells.
- It is fixed, so every check measures the same thing.
- It is small enough to run in 3.3 s for TCN-P (5.0 s for TCN-EVF).

**The weighted mean.** Each batch's loss is weighted by its scored cells,

$$\bar{\mathcal L} = \frac{\sum_b n_b\,\mathcal L_b}{\sum_b n_b},$$

because a batch of 30 cells must not count like one of 3,168.

**Early stopping** (Prechelt 1998). Keep the weights of the best check, and stop after `patience` checks without
improvement. On the curve 0.69, 0.59, 0.55, 0.56, 0.57, 0.58, 0.50 with patience 3, it stops after check 6 and keeps
0.55: it never sees the 0.50.

**The phase switch resets the comparison.** The cos loss lives in [0, 2] and the NLL in (−∞, ∞). TCN-EVF's best cos
was 0.4635, and its first NLL check was 2.093. Compared across the switch, every NLL check would look worse, and the
run would stop three checks later with the cos weights.

**What the selected model is.** In the NLL phase the selection is on the NLL, so on calibration as well as accuracy.
On the 1/16 part the two parted ways:
- TCN-P's validation NLL rose after step 175 (2.645, 2.405, 2.726), while its training NLL fell to 0.73. κ fitted the
  30 training sessions, and patience stopped the run at step 250.
- TCN-EVF's median error went on falling, from 33.72° to 29.61°, while its NLL rose from 1.890 to 2.357.

Record both curves. Lesson 8's reliability table says which kind of model you kept.

### 3.4 Determinism

`torch.manual_seed(seed)` first, the initialisation seeded before the model is built, a seeded `generator` for the
shuffle, and no other randomness. On the CPU two runs then end bitwise equal; the kit checks it, and so does
`check_train.py` line 2.
- On `mps` this was not tested, so don't claim bitwise reproducibility there.
- Report three seeds instead (Lesson 10).

### 3.5 What a run costs

Measured on this Mac (`mps`, 4 workers, batch 32 windows = 480 sequences):

| | one batch, median | an epoch of the 1/16 part (75 batches) | one validation (1,000 windows) |
|---|---|---|---|
| TCN-P (`PodTCN`) | 0.246 s | 22.7 s (the first batch 3.32 s: the workers start) | 3.3 s (7.7 s the first time) |
| TCN-EVF | 0.346 s | 28.9 s | 5.0 s |

**What that implies for longer runs** (a product of these numbers, not a timed run): an epoch of the 1/4 part is
380 batches, about 1.6 minutes for TCN-P plus two validations. The whole training split is 1,693 batches, about 7
minutes.
- LEARN_THE_MODEL G6's "about 6 min" for the 1/4 part was an estimate made before any network existed.
- Ten epochs on the 1/4 part stay far inside rule 13's 8 hours and 20 GB: a checkpoint is 0.6 MB.

---

## 4. The build, function by function

**Study first:**
- PyTorch's *Optimizing Model Parameters* tutorial;
- Karpathy, *A Recipe for Training Neural Networks* (2019);
- Loshchilov & Hutter 2019, §2 and §3;
- the PyTorch docs for `torch.optim.AdamW`, `clip_grad_norm_`, `Module.train`/`eval`, `state_dict` and
  `torch.save`.

Full references are in §10.

### 4.0 `soft_clamp` and `PodTCN`: TCN-P as it is trained (add to `models.py`)

**1. What it must do.**
- `soft_clamp(x, lo, hi)` maps any real tensor smoothly into (lo, hi), with slope 1 at the middle.
- `PodTCN()` is `TCN(37)` with channel 2 passed through `soft_clamp(·, −5, 12)`. It has the same 145,667
  parameters and the same (N, 3, T) contract.
- `TCN` itself stays raw: the kit counts its parameters, and TCN-EVF uses it as its context network.

**2. Where it sits.**
`launcher → PodTCN.forward → TCN.forward, soft_clamp`. Lesson 8's wrapper loads a `PodTCN` state_dict.

**3. The mental image.** A spring at each end of the range instead of a wall. A wall (a hard clamp) stops the value
and the gradient; a spring slows the value and still pulls it back.

**4. The mathematics.** §3.2. Worked values for [−5, 12] (m = 3.5, h = 8.5):

| x | −100 | −5 | 3.5 | 12 | 100 |
|---|---|---|---|---|---|
| soft_clamp(x) | −5.0 | −2.9736 | 3.5 | 9.9736 | 12.0 |
| slope | 0 (float32) | 0.420 | 1.000 | 0.420 | 0 (float32) |

**5. Notebook questions.**
1. Derive the slope of soft_clamp.
2. Why does the bound belong to TCN-P's forward, not to `TCN`, the loss or the trainer?
3. What do untrained `PodTCN`'s log κ̂ values look like, given that the raw channel starts near 0?
4. Why is TCN-EVF's hard clamp harmless?

**6. Pseudocode:**
```text
soft_clamp(x, lo, hi):   m ← (lo + hi)/2;  h ← (hi − lo)/2;  return m + h·tanh((x − m)/h)
PodTCN.forward(x):       out ← tcn(x)                                    # (N, 3, T)
                         return cat(out[:, 0:2], soft_clamp(out[:, 2:3], −5, 12)) on axis 1
```

**7. Probes.**
```python
>>> x = torch.tensor([-100.0, 3.5, 100.0], requires_grad=True); x.clamp(-5.0, 12.0).sum().backward(); x.grad.tolist()
[0.0, 1.0, 0.0]
>>> torch.tensor(200.0).exp().item()       # what an unbounded log κ of 200 becomes in float32
inf
```

**8. Write it:**
```python
def soft_clamp(x: Tensor, lo: float, hi: float) -> Tensor:
    """A smooth clamp into (lo, hi): slope 1 at the middle, and a gradient that only fades towards the edges."""


class PodTCN(nn.Module):
    """TCN-P as trained: the reference TCN on the 37 pod inputs, with log kappa softly bounded to LOG_KAPPA_RANGE."""

    def __init__(self, in_features: int = 37, **kwargs) -> None: ...

    def forward(self, x: Tensor) -> Tensor: ...
```

**9. Check** (`check_podtcn.py`):
```python
"""Lesson 7, function 0: soft_clamp and PodTCN (added to mesqsim/learn/models.py)."""
import torch

from mesqsim.learn.models import LOG_KAPPA_RANGE, PodTCN, soft_clamp

x = torch.tensor([-100.0, -5.0, 3.5, 12.0, 100.0], requires_grad=True)
y = soft_clamp(x, *LOG_KAPPA_RANGE)
y.sum().backward()
print([round(v, 4) for v in y.tolist()])                                           # 1: inside (-5, 12), always
print([f"{v:.2e}" for v in x.grad.tolist()])                                       # 2: the slope
torch.manual_seed(0)
net = PodTCN()
out = net(torch.randn(2, 37, 576))
print(sum(p.numel() for p in net.parameters()), tuple(out.shape),
      round(out[:, 2].min().item(), 3), round(out[:, 2].max().item(), 3))          # 3: TCN-P's count; log kappa
```

Expected:
```text
[-5.0, -2.9736, 3.5, 9.9736, 12.0]
['0.00e+00', '4.20e-01', '1.00e+00', '4.20e-01', '0.00e+00']
145667 (2, 3, 576) -0.276 0.851
```

<details>
<summary><b>THE BACK</b>: open only after you have tried</summary>

**10. Answers.**
1. $\frac{d}{dx}\big[m + h\tanh((x-m)/h)\big] = \operatorname{sech}^2((x-m)/h)$: 1 at x = m.
2. It defines what channel 2 *means* for TCN-P. The kit needs `TCN` raw; the loss must accept κ = 10⁷; and the
   wrapper of Lesson 8 must see exactly what training saw.
3. Near 0 maps to $3.5 + 8.5\tanh(-3.5/8.5) = 0.19$, so κ̂ ≈ 1.2. Check line 3 prints −0.276 to 0.851.
4. Its log κ is log s + log|h|, which the cos phase does not inflate, and it starts inside the range (2.1 to 3.3,
   Lesson 6 §3.5).

**11. Hints.**
1. `mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)`.
2. `PodTCN` owns `self.tcn = TCN(in_features, **kwargs)`.
3. `torch.cat((out[:, :2], soft_clamp(out[:, 2:3], *LOG_KAPPA_RANGE)), dim=1)`.

**12. Reference.**
```python
def soft_clamp(x: Tensor, lo: float, hi: float) -> Tensor:
    """A smooth clamp into (lo, hi): slope 1 at the middle, and a gradient that only fades towards the edges."""
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return mid + half * torch.tanh((x - mid) / half)


class PodTCN(nn.Module):
    """TCN-P as trained: the reference TCN on the 37 pod inputs, with log kappa softly bounded to LOG_KAPPA_RANGE."""

    def __init__(self, in_features: int = 37, **kwargs) -> None:
        super().__init__()
        self.tcn = TCN(in_features, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        out = self.tcn(x)
        return torch.cat((out[:, :2], soft_clamp(out[:, 2:3], *LOG_KAPPA_RANGE)), dim=1)
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| `torch.tanh(...)` | smooth, odd, bounded, and its slope is known in closed form | `torch.sigmoid` works too, but its slope at the middle is ¼: rescale it, or learning slows 4× |
| `**kwargs` passed to `TCN` | one place for the widths and dilations | re-listing TCN's defaults: two copies that drift apart |
| composition, `self.tcn` | the state_dict keys become `tcn.blocks.0...`; Lesson 8 loads them into a `PodTCN` | loading a `PodTCN` checkpoint into a bare `TCN`: `Missing key(s) in state_dict` |
| `torch.cat` of a slice and a function of a slice | no in-place write into `out`, so autograd stays correct | `out[:, 2] = soft_clamp(...)` in place: an autograd error, or a silently wrong gradient |

**14. Master it.**
1. Train `PodTCN` with `x.clamp(-5, 12)` instead for 4 epochs on the 1/16 part with §5's command. Reproduce the 12°
   loss of direction at the switch.
2. Replace tanh with a learned range (two parameters, lo and hi) and argue why that is a bad idea for calibration.

Next: one batch's loss.
</details>

---

### 4.1 `batch_loss`: one batch, one number

**1. What it must do.** It takes the model, a batch dict (`x` (N, C, T) float32, `theta` (N, T), `mask` (N, T)), a
device and `nll: bool`. It returns the masked loss (a 0-d tensor attached to the graph) and the number of scored
cells (an int). It moves the batch to the device and never changes the model's mode.

**2. Where it sits.**
`train → batch_loss → model.forward, split_output, cos_loss / von_mises_nll`.

**3. The mental image.** One turn of a crank: a batch goes in, one number comes out, with the whole graph behind it,
ready for `backward`.

**4. The mathematics.** $\mathcal L = \mathcal L_{\cos}$ or $\mathrm{NLL}$ over the batch's scored cells (Lesson 6).
`n` is $\lvert\mathcal M\rvert$, which `evaluate` needs for its weights.

**5. Notebook questions.**
1. Why return `n` as well as the loss?
2. Why `non_blocking=True` in `.to(device)`?
3. What breaks if `batch_loss` called `model.eval()`?

**6. Pseudocode:**
```text
1  x, θ, mask ← the batch's three tensors, on the device
2  cos_sin, log κ ← split_output(model(x))
3  loss ← NLL if nll else cos loss
4  return loss, number of True cells
```

**7. Probes.**
```python
>>> w = torch.tensor(1.0, requires_grad=True)
>>> for _ in range(2): (3 * w).backward()        # no zero_grad between the two: gradients add up
>>> w.grad.item()
6.0
>>> loss = (3 * w); float(loss)                  # float() of a tensor that requires grad
UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
>>> loss.item()                                  # .item() does not warn
3.0
```

**8. Write it:**
```python
def batch_loss(model: nn.Module, batch: dict[str, Tensor], device: torch.device, nll: bool) -> tuple[Tensor, int]:
    """One batch's masked loss (the NLL if ``nll``, else the cos loss) and its number of scored cells."""
```

**9. Check** (`check_batch_loss.py`):
```python
"""Lesson 7, function 1: batch_loss."""
import torch

from mesqsim.learn.models import TCN
from mesqsim.learn.train import batch_loss

torch.manual_seed(0)
net = TCN(25)
g = torch.Generator().manual_seed(0)
x = torch.randn(2, 25, 300, generator=g)
mask = torch.ones(2, 300, dtype=torch.bool)
mask[:, :100] = False                                                              # a warm-up, as in the loader
batch = {"x": x, "theta": torch.atan2(x[:, 1], x[:, 0]), "mask": mask}
for nll in (False, True):
    loss, n = batch_loss(net, batch, torch.device("cpu"), nll)
    print(round(loss.item(), 4), n, loss.requires_grad)                            # 1, 2: cos, then NLL
```

Expected:
```text
0.9081 400 True
1.9442 400 True
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. `evaluate` weights batches by their scored cells (§3.3), and the history can report cells.
2. With pinned memory (`pin_memory=True` in the `DataLoader`) it lets the copy to the GPU overlap other work.
   Without it, as here, the copy is simply synchronous; and on the CPU it is a no-op. It is never wrong.
3. Nothing visible for these networks, which have no dropout or batch norm. It is still the wrong place: the trainer
   owns the mode, and a later network with dropout would silently train without it.

**11. Hints.**
1. A generator expression over `("x", "theta", "mask")` moves all three.
2. `split_output(model(x))`.
3. A conditional expression picks the loss.

**12. Reference.**
```python
def batch_loss(model: nn.Module, batch: dict[str, Tensor], device: torch.device, nll: bool) -> tuple[Tensor, int]:
    """One batch's masked loss (the NLL if ``nll``, else the cos loss) and its number of scored cells."""
    x, theta, mask = (batch[k].to(device, non_blocking=True) for k in ("x", "theta", "mask"))
    cos_sin, log_kappa = split_output(model(x))
    loss = von_mises_nll(cos_sin, log_kappa, theta, mask) if nll else cos_loss(cos_sin, theta, mask)
    return loss, int(mask.sum())
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| unpacking a generator into three names | one line, and a missing key fails loudly with `KeyError` | `batch["x"].to(device)` three times: one of the three is forgotten, and you get `Expected all tensors to be on the same device` |
| `split_output(model(x))` | the one place that knows the layout (Lesson 6) | slicing here by hand: a second layout to keep in step |
| `int(mask.sum())` | a Python int for weighting; it syncs once per batch, which is cheap next to 0.246 s | returning the tensor: the history then holds tensors, and `json.dumps` fails |
| no `.item()` on the loss here | the caller needs the graph for `backward` | `loss.item()` here: a float, and `backward` is impossible |

**14. Master it.**
1. Add `fit_kappa: bool` that adds `von_mises_nll(cos_sin.detach(), log_kappa, ...)` to the cos loss, and explain
   with Lesson 6 §3.3 why the detach keeps the mean's gradient exactly the cos loss's.
2. Return the batch's median error as a third value, computed without breaking the graph, and measure the cost per
   batch on `mps`.

Next: the same over a whole loader, without gradients.
</details>

---

### 4.2 `evaluate`: the validation numbers

**1. What it must do.** It takes the model, a loader and a device, and returns a dict:
- `val_cos` and `val_nll`, weighted by scored cells;
- `val_median_deg`, the median absolute error in degrees, wrapped by `mesqsim.conventions.wrap_rad` (rule 7);
- `val_cells`.

It runs in eval mode under `torch.no_grad()`, and restores the model's mode afterwards.

**2. Where it sits.**
`train.check → evaluate → model.forward, cos_loss, von_mises_nll, wrap_rad`.

**3. The mental image.** An exam on a fixed paper: the same 1,000 windows every time, no notes taken (no gradients),
marked cell by cell.

**4. The mathematics.**
- **The weights** are those of §3.3.
- **The median of $\lvert\mathrm{wrap}(\hat\theta - \theta)\rvert$** over all scored cells needs every error, so
  collect them; at 3,932,809 cells that is 31 MB in float64.
- **Worked, from check line 1:** two batches of 300 and 30 cells give `val_cells` 330, and each batch's loss weighs
  300/330 and 30/330.

**5. Notebook questions.**
1. Why `wrap_rad` and not your own `(d + π) % 2π − π`?
2. What changes if `evaluate` forgets `model.eval()`, for these networks and for one with dropout?
3. Why move the errors to the CPU before `.double()`?

**6. Pseudocode:**
```text
1  remember the mode; eval mode
2  for each batch: forward; add n·cos and n·NLL; add n; keep the masked errors θ̂ − θ (on the CPU, float64)
3  restore the mode
4  return the sums / cells, the median |wrap(errors)| in degrees, the cells
```

**7. Probes.**
```python
>>> net.eval(); net.training
False
>>> with torch.no_grad(): y = net(x)
>>> y.requires_grad
False
>>> torch.zeros(3, device="mps").double()
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
```

**8. Write it:**
```python
@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable[dict[str, Tensor]], device: torch.device) -> dict[str, float]:
    """The cos loss and the NLL, weighted by scored cells, and the median error in degrees, in eval mode."""
```

**9. Check** (`check_evaluate.py`):
```python
"""Lesson 7, function 2: evaluate."""
import torch

from mesqsim.learn.models import TCN
from mesqsim.learn.train import evaluate

torch.manual_seed(0)
net = TCN(25).train()
g = torch.Generator().manual_seed(1)
batches = []
for n_scored in (300, 30):                                                         # two batches of unequal weight
    x = torch.randn(2, 25, 300, generator=g)
    mask = torch.zeros(2, 300, dtype=torch.bool)
    mask[:, 300 - n_scored // 2:] = True
    batches.append({"x": x, "theta": torch.atan2(x[:, 1], x[:, 0]), "mask": mask})
r = evaluate(net, batches, torch.device("cpu"))
print({k: round(v, 4) for k, v in r.items()})                                      # 1: cell-weighted means
print(net.training, torch.is_grad_enabled())                                       # 2: mode restored, grad on
```

Expected:
```text
{'val_cos': 0.9648, 'val_nll': 1.9913, 'val_median_deg': 87.1471, 'val_cells': 330}
True True
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. Rule 7: one convention per quantity, imported. Your formula wraps to [−π, π), the repository's to (−π, π].
2. For these networks nothing changes. With dropout, validation would be noisy, and lower than the model deserves.
3. `mps` has no float64 (probe 3).

**11. Hints.**
1. `was_training = model.training`, then `model.train(was_training)` at the end.
2. Accumulate `float(loss) * n`; collect `(theta_hat - theta)[mask].cpu().double().numpy()`.
3. `np.median(np.rad2deg(np.abs(wrap_rad(np.concatenate(errors)))))`.

**12. Reference.**
```python
@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable[dict[str, Tensor]], device: torch.device) -> dict[str, float]:
    """The cos loss and the NLL, weighted by scored cells, and the median error in degrees, in eval mode."""
    was_training = model.training
    model.eval()
    sums, cells, errors = {"cos": 0.0, "nll": 0.0}, 0, []
    for batch in loader:
        x, theta, mask = (batch[k].to(device) for k in ("x", "theta", "mask"))
        cos_sin, log_kappa = split_output(model(x))
        n = int(mask.sum())
        sums["cos"] += float(cos_loss(cos_sin, theta, mask)) * n
        sums["nll"] += float(von_mises_nll(cos_sin, log_kappa, theta, mask)) * n
        cells += n
        theta_hat = torch.atan2(cos_sin[..., 1], cos_sin[..., 0])
        errors.append((theta_hat - theta)[mask].cpu().double().numpy())
    model.train(was_training)
    err_deg = np.rad2deg(np.abs(wrap_rad(np.concatenate(errors)))) if errors else np.array([np.nan])
    return {"val_cos": sums["cos"] / max(cells, 1), "val_nll": sums["nll"] / max(cells, 1),
            "val_median_deg": float(np.median(err_deg)), "val_cells": cells}
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| `@torch.no_grad()` | no graph is built: less memory, and faster | without it, every validation batch keeps its graph until the next line: memory grows with the batches |
| `was_training` ... `model.train(was_training)` | leaves the caller's mode as it was | `model.train()` at the end always: wrong if a caller validates an eval-mode model |
| `float(...) * n` | under `no_grad` there is no warning (the tensors require no grad), and the sum is a Python float | summing tensors on `mps`: one sync per batch anyway, and tensors leak into the history |
| `.cpu().double()` | `mps` has no float64; move first | `.double().cpu()`: the `TypeError` of probe 3, which stopped this lesson's first run |
| `wrap_rad` from `mesqsim.conventions` | rule 7 | `atan2(sin d, cos d)` written here: a second wrap, with −π allowed |
| `if errors else` | an empty loader returns NaN, not a crash | `np.concatenate([])`: `ValueError: need at least one array to concatenate` |

**14. Master it.**
1. Add `val_p90_deg` and the share of cells with error under 10°, then plot both against the step for §5's run.
2. Add the per-pod median (the batch's row n is pod n % 15) and find the worst pod after the 1/16 run.

Next: where the weights go.
</details>

---

### 4.3 `save_checkpoint`: weights out of the repository

**1. What it must do.** It takes a path, a state_dict, the cfg and the history. It writes one file with all three,
creates the folder if needed, and returns the resolved path. A path inside the repository is a `ValueError`.

**2. Where it sits.**
`train.check (on every improvement) → save_checkpoint → torch.save`. Lesson 8's wrapper calls `torch.load`.

**3. The mental image.** A lab notebook page stapled to the sample: the weights, how they were made (cfg), and the
curve that chose them (history), in one file that can never be mixed up.

**4. The mathematics.** None. The rule is CLAUDE.md rule 3: weights never enter git. `*.pt` is git-ignored, but a
check in code catches a wrong `save_to` before anything is written.

**5. Notebook questions.**
1. Why store cfg and history next to the weights?
2. Why `resolve()` before the check?
3. What does `torch.load` need to read this file, given its default `weights_only=True`?

**6. Pseudocode:**
```text
1  path ← absolute path
2  if path is under the repository's root: ValueError
3  make its folder; torch.save({state_dict, cfg, history}, path); return path
```

**7. Probes.**
```python
>>> from pathlib import Path
>>> Path("/a/b/c.pt").is_relative_to("/a"), Path("/x/c.pt").is_relative_to("/a")
(True, False)
>>> net = nn.Linear(2, 1); best = net.state_dict()          # NOT a copy: it shares the tensors
>>> opt = torch.optim.SGD(net.parameters(), lr=0.1); net(torch.ones(1, 2)).sum().backward(); opt.step()
>>> torch.equal(best["bias"], net.bias)                     # "best" moved with the model
True
```

**8. Write it:**
```python
def save_checkpoint(path: str | Path, state: dict[str, Tensor], cfg: dict, history: list[dict]) -> Path:
    """Save the weights, the settings and the history to ``path``, which must lie outside the repository (rule 3)."""
```

**9. Check** (`check_save.py`; it writes and deletes one small file under `$MESQ_OUTPUT_DIR/models/`):
```python
"""Lesson 7, function 3: save_checkpoint. Writes one small file under $MESQ_OUTPUT_DIR/models/lesson7_check.pt."""
import torch

from mesqsim.learn.models import TCN
from mesqsim.learn.train import save_checkpoint
from mesqsim.paths import REPO_ROOT, output_dir

net = TCN(25)
p = save_checkpoint(output_dir() / "models" / "lesson7_check.pt", net.state_dict(), {"seed": 0}, [{"step": 1}])
ck = torch.load(p)                                                                 # weights_only=True by default
print(sorted(ck), len(ck["state_dict"]), ck["cfg"], ck["history"])                 # 1: what a checkpoint holds
try:
    save_checkpoint(REPO_ROOT / "weights.pt", net.state_dict(), {}, [])
except ValueError as e:
    print(type(e).__name__, "is inside the repository" in str(e))                   # 2: never inside the repository
p.unlink()
```

Expected:
```text
['cfg', 'history', 'state_dict'] 28 {'seed': 0} [{'step': 1}]
ValueError True
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. A checkpoint without its settings cannot be reproduced or described in a model card (LEARN_THE_MODEL, *After the
   two days*).
2. A relative path, or one with `..`, would otherwise escape the check.
3. Nothing extra: tensors, dicts, lists, strings and floats are all allowed under `weights_only=True`. Check line 1
   loads it that way.

**11. Hints.**
1. `path = Path(path).resolve()`.
2. `if path.is_relative_to(REPO_ROOT): raise ValueError(...)`.
3. `path.parent.mkdir(parents=True, exist_ok=True)`.

**12. Reference.**
```python
def save_checkpoint(path: str | Path, state: dict[str, Tensor], cfg: dict, history: list[dict]) -> Path:
    """Save the weights, the settings and the history to ``path``, which must lie outside the repository (rule 3)."""
    path = Path(path).resolve()
    if path.is_relative_to(REPO_ROOT):
        raise ValueError(f"save_checkpoint: {path} is inside the repository; weights go under $MESQ_OUTPUT_DIR/models")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "cfg": cfg, "history": history}, path)
    return path
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| `Path(path).resolve()` | absolute, with `..` and symlinks resolved | checking the string: `../ml_mesquite/x.pt` slips through |
| `is_relative_to(REPO_ROOT)` | Python 3.9+; exact containment | `str(path).startswith(str(REPO_ROOT))`: also matches a sibling folder `ml_mesquite_old` |
| the message names the right place | the error says what to do | a bare `ValueError()` |
| one dict in one file | weights, settings and curve travel together | three files: one gets lost or overwritten |

**14. Master it.**
1. Write `load_checkpoint(path, model)` that loads the weights into `model` with `strict=True` and returns cfg and
   history. Test it on §5's run.
2. Make `save_checkpoint` atomic: write to `path.with_suffix(".tmp")`, then `os.replace`. Explain what a crash during
   `torch.save` would otherwise leave behind.

Next: the loop itself.
</details>

---

### 4.4 `train`: the loop

**1. What it must do.** The contract of §2.
- **The phases.** The cos loss for `cos_epochs` epochs, then the NLL. The best score and the patience reset at the
  switch.
- **Each step:** zero the gradients, backward, clip to `grad_clip_norm`, AdamW step.
- **Validation:** every `val_every` batches and once at the end. Keep a deep copy of the best weights of the
  current phase, save them if `save_to` is set, and stop after `patience` bad checks.
- **At the end,** restore the best weights and return the history.
- **On a non-finite loss,** raise `FloatingPointError` instead of training on NaN.

**2. Where it sits.**
`launcher, kit test → train → batch_loss, evaluate, save_checkpoint, torch.optim.AdamW, clip_grad_norm_`.

**3. The mental image.** A climber with a rope and a logbook: a step at a time (AdamW), never a step longer than the
rope allows (clipping), a note at every checkpoint (validation), and back to the best ledge when the route stops
improving (early stopping).

**4. The mathematics.** §3.1–§3.4.
- **The phases, worked.** With `epochs` 6, `cos_epochs` 3 and `val_every` 1 on the kit's one-batch loader, the checks
  are steps 1–3 in phase cos and steps 4–6 in phase nll (check line 3).
- **Worked, the kit's test:** the cos loss falls from 0.8964 to below 0.09, and the checks happen at steps 200 and
  300 (check line 1).

**5. Notebook questions.**
1. Why seed inside `train` *and* before building the model?
2. Why must `best_state` be a deep copy (probe 2 of §4.3)?
3. Why validate once more at the end?
4. A learning rate 100× too high: what do you expect to see with the cos loss and clipping? (Probe 2 below.)

**6. Pseudocode:**
```text
1  seed; c ← DEFAULTS | cfg; move the model; AdamW
2  for epoch in 0 .. epochs−1:
3      nll ← epoch ≥ cos_epochs;  at the switch: best ← ∞, bad ← 0
4      for each batch:
5          loss ← batch_loss;  non-finite → FloatingPointError
6          zero_grad; backward; clip; step; step += 1
7          every val_every steps: check() → stop?
8  a final check if any step has run since the last
9  load the best weights; return the history

check(): row ← step, epoch, phase, mean training loss, seconds, evaluate(...)
         score ← val_nll or val_cos;  better → best, copy the weights, save;  else bad += 1
         append the row;  return bad ≥ patience
```

**7. Probes.**
```python
>>> {"lr": 1e-3, "val_every": 200} | {"val_every": 25}         # later keys win (Python 3.9+)
{'lr': 0.001, 'val_every': 25}
>>> p = nn.Parameter(torch.zeros(3)); p.grad = torch.tensor([3.0, 4.0, 0.0])
>>> nn.utils.clip_grad_norm_([p], 1.0).item(), p.grad.tolist()  # returns the norm before clipping
(5.0, [0.6000000238418579, 0.800000011920929, 0.0])
```

**A learning rate far too high**, on the kit's tiny batch, AdamW, 60 steps. The cos loss at steps 0, 10, 30 and 59:
- lr 3·10⁻³: 0.8964, 0.1203, 0.0036, 0.0001;
- lr 0.3: 0.8964, 0.5374, 0.5024, 0.5029;
- lr 3.0: 0.8964, 0.5, 0.5, 0.5, while the raw outputs reach 8.5·10²⁷.

No NaN appears. The cos loss ignores scale, and the clip bounds every gradient. So a learning rate that is too high
shows up as a stall, not a crash.

**8. Write it:**
```python
DEFAULTS = {"weight_decay": 1e-2, "grad_clip_norm": 1.0, "val_every": 200, "patience": 3, "device": "cpu",
            "save_to": None, "verbose": False}
"""The optional keys of ``cfg`` and their defaults (assumption; configs/twin.yaml, learning: comments)."""


def train(model: nn.Module, train_loader: Iterable[dict[str, Tensor]], val_loader: Iterable[dict[str, Tensor]],
          cfg: dict) -> list[dict]:
    """Train ``model`` in place; return the history, one dict per validation. The best weights of the last phase are
    restored at the end. ``cfg`` needs ``epochs``, ``lr`` and ``seed``; ``cos_epochs`` defaults to all epochs."""
```

**9. Check** (`check_train.py`), then `python -m pytest tests/test_model_kit.py -k overfit`:
```python
"""Lesson 7, function 4: train. The kit's overfit test, plus the two phases."""
import torch

from mesqsim.learn.loss import cos_loss, split_output
from mesqsim.learn.models import TCN
from mesqsim.learn.train import train

g = torch.Generator().manual_seed(0)
x = torch.randn(2, 25, 300, generator=g)
batch = {"x": x, "theta": torch.atan2(x[:, 1], x[:, 0]), "mask": torch.ones(2, 300, dtype=torch.bool)}


def run(cfg):
    torch.manual_seed(0)
    net = TCN(25)
    with torch.no_grad():
        before = cos_loss(split_output(net(x))[0], batch["theta"], batch["mask"]).item()
    history = train(net, [batch], [batch], cfg)
    with torch.no_grad():
        after = cos_loss(split_output(net(x))[0], batch["theta"], batch["mask"]).item()
    return net, before, after, history


a, before, after, h = run({"epochs": 300, "lr": 3e-3, "seed": 0})
b, *_ = run({"epochs": 300, "lr": 3e-3, "seed": 0})
print(round(before, 4), after < 0.1 * before, [r["step"] for r in h])               # 1: the kit's 90 %; two checks
print(all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values(), strict=True)))  # 2
*_, h = run({"epochs": 6, "cos_epochs": 3, "lr": 3e-3, "seed": 0, "val_every": 1})
print([(r["step"], r["phase"]) for r in h])                                        # 3: cos, then NLL
```

Expected:
```text
0.8964 True [200, 300]
True
[(1, 'cos'), (2, 'cos'), (3, 'cos'), (4, 'nll'), (5, 'nll'), (6, 'nll')]
```

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. Seeding inside makes `train` deterministic by itself (the shuffle-free kit test). Seeding before building the
   model fixes the initialisation, which `train` cannot reach.
2. `state_dict()` returns the live tensors. Without `.clone()`, "best" moves with every step (probe 2 of §4.3), and
   the restore at the end restores nothing.
3. Steps after the last multiple of `val_every` would otherwise never be judged. The kit's 300 steps with
   `val_every` 200 need the check at 300.
4. A stall near 0.5 with exploding raw outputs, not a NaN (probe 3).

**11. Hints.**
1. A nested `check(epoch, nll)` with `nonlocal` for the four running values.
2. `best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}`.
3. A `stop` flag breaks out of both loops.

**12. Reference.**
```python
def train(model: nn.Module, train_loader: Iterable[dict[str, Tensor]], val_loader: Iterable[dict[str, Tensor]],
          cfg: dict) -> list[dict]:
    """Train ``model`` in place; return the history, one dict per validation. The best weights of the last phase are
    restored at the end. ``cfg`` needs ``epochs``, ``lr`` and ``seed``; ``cos_epochs`` defaults to all epochs."""
    torch.manual_seed(cfg["seed"])
    c = DEFAULTS | cfg
    device = torch.device(c["device"])
    cos_epochs = c.get("cos_epochs", c["epochs"])
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    history: list[dict] = []
    best_state, best, bad, step, running, t0 = None, math.inf, 0, 0, [], time.perf_counter()

    def check(epoch: int, nll: bool) -> bool:
        """Validate, keep the best weights of this phase, and say whether patience has run out."""
        nonlocal best_state, best, bad, running
        row = {"step": step, "epoch": epoch, "phase": "nll" if nll else "cos",
               "train_loss": float(np.mean(running)) if running else math.nan,
               "seconds": time.perf_counter() - t0} | evaluate(model, val_loader, device)
        running = []
        score = row["val_nll"] if nll else row["val_cos"]
        if score < best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if c["save_to"]:
                save_checkpoint(c["save_to"], best_state, cfg, history + [row])
        else:
            bad += 1
        history.append(row | {"best": best})
        if c["verbose"]:
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in history[-1].items()),
                  flush=True)
        return bad >= c["patience"]

    stop, epoch, nll = False, 0, False
    for epoch in range(c["epochs"]):
        nll = epoch >= cos_epochs
        if epoch == cos_epochs and epoch > 0:
            best, bad = math.inf, 0  # the loss has changed: comparisons start again
        for batch in train_loader:
            loss, _ = batch_loss(model, batch, device, nll)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"train: loss {loss.item()} at step {step}, epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip_norm"])
            opt.step()
            step += 1
            running.append(loss.item())
            if step % c["val_every"] == 0 and check(epoch, nll):
                stop = True
                break
        if stop:
            break
    if running or not history:
        check(epoch, nll)
    if best_state is not None:
        model.load_state_dict(best_state)
    return history
```

The module's header needs `import math`, `import time`, `from collections.abc import Iterable`,
`from pathlib import Path`, `import numpy as np`, `import torch`, `from torch import Tensor, nn`,
`from ..conventions import wrap_rad`, `from ..paths import REPO_ROOT` and
`from .loss import cos_loss, split_output, von_mises_nll`.

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| `torch.manual_seed(cfg["seed"])` first | determinism (the kit) | seeding after the optimiser or the first batch: two runs differ |
| `c = DEFAULTS \| cfg` | the defaults, overridden by the caller's keys | `cfg.get(...)` scattered through the function: defaults in ten places |
| `model.to(device).train()` | `.to` and `.train` both return the module | `.to` on a tensor returns a copy, but on a module it moves in place; mixing the two up is the classic device bug |
| AdamW, not Adam | decoupled decay (§3.1) | `Adam(weight_decay=0.01)`: a decay 100× larger on weights with small gradients (probe P6: 0.999000 against 0.999990) |
| `nonlocal` | `check` updates the loop's running values | without it, `best = score` makes a new local, and `UnboundLocalError: cannot access local variable 'best' where it is not associated with a value` |
| the reset at `epoch == cos_epochs` | the NLL is not comparable with the cos loss (§3.3) | without it, every NLL check is "worse", and the run stops after three with the cos weights |
| `torch.isfinite(loss)` → raise | a NaN stops the run where it happened (the raw-head run: step 164) | training on: NaN weights, and every later check NaN |
| `zero_grad(set_to_none=True)` | gradients do not add up across steps (probe 1 of §4.1: 6.0 instead of 3.0) | forgetting it: the effective learning rate grows with the step |
| `clip_grad_norm_` after `backward`, before `step` | it acts on the gradients that `step` uses | clipping before `backward`: it clips the previous step's gradients |
| `loss.item()` | a float for the history, no warning | `float(loss)`: `UserWarning: Converting a tensor with requires_grad=True to a scalar ...` |
| `{k: v.detach().clone() ...}` | a real copy of the best weights | `best_state = model.state_dict()`: an alias (probe 2 of §4.3) |
| `stop, epoch, nll = False, 0, False` | defined even when `epochs` is 0 | `NameError` at the final check |
| `model.load_state_dict(best_state)` | the model handed back is the selected one | returning the last weights: the reported validation numbers belong to another model |

**14. Master it.**
1. **Learning-rate warm-up and cosine decay.** Add `torch.optim.lr_scheduler.OneCycleLR` with the total number of
   steps. Log the learning rate in the history, and compare §5's curve with and without it.
2. **The κ-fit recipe.** Add `fit_kappa` to `batch_loss` (§4.1, drill 1), run §5's command with it, and reproduce
   this lesson's finding: a validation cos of 0.5313 at step 150 against 0.5246, and a best validation NLL of 2.399
   against 1.826.

Next: the launcher.
</details>

---

### 4.5 The launcher, `scripts/train_tcnp.py`

**1. What it must do.**
- Parse the run's settings.
- Build the training loader (a seeded shuffle, 4 workers) and the fixed 1,000-window validation loader.
- Build `PodTCN` or `TCNEVF` after seeding, call `train`, and write the history next to the weights.
- Run detached, under the guard `if __name__ == "__main__":`.

**2. Where it sits.**
The shell (`nohup … &`) → `main` → `WindowDataset`, `DataLoader`, `PodTCN`/`TCNEVF`, `train`.

**3. The mental image.** The lab bench: it lays out the samples and the instrument, starts the measurement, and
files the logbook. The science is in `train`; this is the setup.

**4. The mathematics.** None. Two facts of this Mac:
- **Data workers start by `spawn`.** A worker re-imports the main module, so code outside the guard runs again in
  every worker. Without the guard, this lesson's first script stopped with: `RuntimeError: An attempt has been made to
  start a new process before the current process has finished its bootstrapping phase.`
- **Workers and memory.** Each worker opens its own HDF5 files (Lesson 2's `__getstate__`). 4 workers is the course's
  setting for this 17 GB Mac.

**5. Notebook questions.**
1. Why is the validation set sorted and drawn with its own `default_rng(0)`, independent of `--seed`?
2. Why a fresh `torch.Generator().manual_seed(seed)` for the shuffle?
3. Why `persistent_workers=True`?

**6. Pseudocode:**
```text
1  parse --model --part --epochs --cos-epochs --lr --seed --device --val-every --workers --out
2  train_ds ← WindowDataset(train, part);  val_ds ← WindowDataset(val);  keep ← 1,000 fixed indices
3  loaders: train (shuffle, seeded generator), val (Subset(keep), no shuffle); batch 32, collate, workers
4  seed; model ← PodTCN() or TCNEVF();  cfg ← {..., save_to: out/<name>.pt, verbose}
5  history ← train(...);  write out/<name>.json
```

**7. Probes.**
```python
>>> np.sort(np.random.default_rng(0).choice(9400, 1000, replace=False))[:3].tolist()
[2, 23, 31]
```

**8. Write it.** The module docstring and `main() -> None`, then the guard.

**9. Check.** The 1/16 run of §5, which takes about 3 minutes.

<details>
<summary><b>THE BACK</b></summary>

**10. Answers.**
1. So every run, of every seed and model, is judged on the same 1,000 windows.
2. A generator owned by the loader makes the order depend on the seed only, not on any other draw from the global
   RNG.
3. Workers survive between epochs, so the 3.32 s start-up of the first batch is paid once.

**11. Hints.**
1. `argparse` with defaults that mirror the `configs/twin.yaml` comments.
2. One `common` dict for the two loaders' shared settings.
3. `output_dir() / "models"` for `--out`.

**12. Reference.**
```python
"""Train TCN-P or TCN-EVF on twin_v1 (Lesson 7). Run it detached, from the repository root:

    nohup python scripts/train_tcnp.py --part 4 > ../mesquite_work/outputs/models/tcnp_part4_seed0.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from mesqsim.learn.loader import WindowDataset, collate
from mesqsim.learn.models import TCNEVF, PodTCN
from mesqsim.learn.train import train
from mesqsim.paths import output_dir

VAL_WINDOWS = 1000  # assumption: configs/twin.yaml, learning: comments


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=("tcnp", "evf"), default="tcnp")
    p.add_argument("--part", type=int, default=4, help="train on the 1/part share of the training subjects")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--cos-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=output_dir() / "models")
    a = p.parse_args()

    root = output_dir() / "datasets" / "twin_v1"
    train_ds, val_ds = WindowDataset(root, "train", part=a.part), WindowDataset(root, "val")
    keep = np.sort(np.random.default_rng(0).choice(len(val_ds), VAL_WINDOWS, replace=False)).tolist()
    common = {"batch_size": 32, "collate_fn": collate, "num_workers": a.workers, "persistent_workers": a.workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(a.seed), **common)
    val_loader = DataLoader(Subset(val_ds, keep), shuffle=False, **common)

    torch.manual_seed(a.seed)
    model = PodTCN() if a.model == "tcnp" else TCNEVF()
    name = f"{a.model}_part{a.part}_seed{a.seed}"
    cfg = {"epochs": a.epochs, "cos_epochs": a.cos_epochs, "lr": a.lr, "seed": a.seed, "device": a.device,
           "val_every": a.val_every, "save_to": str(a.out / f"{name}.pt"), "verbose": True}
    print(train_ds, val_ds, f"validation on {len(keep)} windows", cfg, sep="\n", flush=True)
    history = train(model, train_loader, val_loader, cfg)
    (a.out / f"{name}.json").write_text(json.dumps(history, indent=1))
    last = history[-1]
    print(f"done: {len(history)} checks; kept the best {last['phase']} loss, {last['best']:.4f}", flush=True)


if __name__ == "__main__":
    main()
```

**13. Line by line.**

| line | why | the pitfall |
|---|---|---|
| the docstring holds the command | the file says how to run it | a command only in your shell history |
| `default="mps" if ... else "cpu"` | the same script runs on a machine without a GPU | a hard-coded `"mps"`: the run fails on any machine without MPS |
| `persistent_workers=a.workers > 0` | `persistent_workers` with 0 workers is an error | `ValueError: persistent_workers option needs num_workers > 0` |
| `Subset(val_ds, keep)` | the dataset stays one object; only the indices are fixed | copying 1,000 windows into memory: 1,000 × 1.3 MB |
| `torch.manual_seed(a.seed)` before the model | the initialisation is part of the run | building the model first: two "seed 0" runs differ |
| `str(a.out / ...)` in cfg | cfg goes into a JSON and a checkpoint; a `Path` is not JSON | `TypeError: Object of type PosixPath is not JSON serializable` |
| the guard | spawn re-imports the module (§4.5, item 4) | the `RuntimeError` above |

**14. Master it.**
1. Add `--resume <checkpoint>`, loading the weights, and continuing the history. What else would you need to save
   for a resumed run to be bitwise the same as an uninterrupted one?
2. Run three seeds of the 1/16 part in sequence with a shell loop, and plot their `val_median_deg` curves together.

Next: §5.
</details>

---

## 5. The runs

**Before any run:** the kit passes (`python -m pytest tests/test_model_kit.py -q`), and `check_*.py` print their
expected outputs.

**1. The 1/16 part, to see the loss fall** (about 3 minutes):
```bash
python scripts/train_tcnp.py --part 16 --epochs 4 --val-every 25
```

**What it printed here for TCN-P (`PodTCN`, seed 0):**

| step | phase | train loss | val cos | val NLL | val median |
|---|---|---|---|---|---|
| 25 | cos | 0.7668 | 0.6879 | 8.299 | 56.12° |
| 75 | cos | 0.2962 | 0.5525 | 9.098 | 45.16° |
| 150 | cos | 0.195 | 0.5246 | 5.999 | 40.86° |
| 175 | nll | 10.89 | 0.5142 | **1.826** (kept) | 39.56° |
| 200 | nll | 0.9809 | 0.5202 | 2.645 | 40.29° |
| 250 | nll | 0.7327 | 0.51 | 2.726 | 38.34° (patience: stopped) |

**For TCN-EVF (`--model evf`, seed 0, the same settings):**
- the cos phase reached 0.4635 (median 32.09°) at step 125;
- the NLL phase kept step 225 (NLL 1.890, median 33.72°);
- by step 300 the median was 29.61°, with NLL 2.357.

**How to read it.**
- **Learning.** Both beat "knows nothing" (cos 1.0293, median 90.76°; Lesson 6 §3.5) within 25 steps.
- **Calibration.** Neither has a validation NLL clearly below log 2π = 1.8379 yet. With 30 training sessions, κ
  fits the training subjects and not new ones. By the end, the training NLL is 0.73 (TCN-P) and 0.49 (TCN-EVF),
  against 2.73 and 2.36 on validation.
- **TCN-EVF ahead of TCN-P.** Its direction is better at equal steps here: 32–34° against 40–41° by step 150. That
  is one seed on 1/16 of the data, a hint for §8 of Lesson 4–5, not a result.

**2. The 1/4 part, the first real model** (estimated at about 20 minutes for 10 epochs; time it):
```bash
nohup python scripts/train_tcnp.py --part 4 > ../mesquite_work/outputs/models/tcnp_part4_seed0.log 2>&1 &
tail -f ../mesquite_work/outputs/models/tcnp_part4_seed0.log
```

**3. Then Lesson 8** scores the kept checkpoint on all 74 validation sessions.

## 6. The tests you write yourself

Put these in `tests/test_train.py`. They run on the CPU in seconds, and they skip until `train.py` exists.

```python
import pytest

torch = pytest.importorskip("torch")
train_mod = pytest.importorskip("mesqsim.learn.train")
models = pytest.importorskip("mesqsim.learn.models")


def _batch():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 25, 120, generator=g)
    return {"x": x, "theta": torch.atan2(x[:, 1], x[:, 0]), "mask": torch.ones(2, 120, dtype=torch.bool)}


def test_the_phases_switch_and_reset():
    torch.manual_seed(0)
    h = train_mod.train(models.TCN(25), [_batch()], [_batch()],
                        {"epochs": 4, "cos_epochs": 2, "lr": 3e-3, "seed": 0, "val_every": 1})
    assert [r["phase"] for r in h] == ["cos", "cos", "nll", "nll"]
    assert h[2]["best"] == h[2]["val_nll"]  # the first NLL check is the best of its phase


def test_weights_never_go_into_the_repository():
    from mesqsim.paths import REPO_ROOT

    with pytest.raises(ValueError):
        train_mod.save_checkpoint(REPO_ROOT / "w.pt", {}, {}, [])


def test_a_nan_loss_stops_the_run():
    b = _batch()
    b["x"][0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        train_mod.train(models.TCN(25), [b], [b], {"epochs": 1, "lr": 1e-3, "seed": 0})
```

**More tests to write:**
1. `evaluate` restores train mode.
2. The weights handed back are those of the best check, not the last.
3. Patience stops a run whose validation loss never improves.

## 7. Conventions and style

- **One responsibility per function.** `batch_loss` computes, `evaluate` measures, `save_checkpoint` writes, and
  `train` decides.
- **Settings in one dict,** with documented defaults labelled `assumption` (CLAUDE.md rule 5's labels, applied to
  Danyal's settings in `learning:`).
- **No print in library code** unless asked (`verbose`). The launcher prints.
- **History as plain floats, ints and strings,** so it goes into JSON and into `torch.load(weights_only=True)`.
- **Long runs detached and checkpointed** (`nohup`, `save_to`): a closed terminal kills its jobs.
- **ruff with line length 120**, hand-formatted.

## 8. Usual mistakes

| what you see | the cause | the fix |
|---|---|---|
| `FloatingPointError: train: loss nan at step 164` just after the switch | TCN-P's raw log κ drifted during the cos epochs | `PodTCN` (§4.0) |
| the median error jumps 12° at the switch | a hard clamp of log κ | `soft_clamp` |
| the run stops three checks after the switch, with the cos weights | no reset of `best` at the switch | reset `best` and `bad` |
| the "best" model equals the last one | `best_state = model.state_dict()` (an alias) | `.detach().clone()` each tensor |
| `TypeError: Cannot convert a MPS Tensor to float64 dtype ...` | `.double()` before `.cpu()` | `.cpu().double()` |
| `RuntimeError: An attempt has been made to start a new process before ...` | no `if __name__ == "__main__":` in the launcher | add the guard |
| the loss stalls near 0.5 | a learning rate far too high (probe 3 of §4.4) | lower it 10×; overfit one batch first |
| two "identical" CPU runs differ | the model built before seeding, or an unseeded shuffle | seed first; a seeded `generator` |
| `UserWarning: Converting a tensor with requires_grad=True to a scalar` | `float(loss)` | `loss.item()` |
| a `.pt` file shows up in `git status` | `save_to` inside the repository | `save_checkpoint` refuses it; use `$MESQ_OUTPUT_DIR/models/` |

## 9. Self-check

1. **Why does the cos phase need a bound on TCN-P's log κ?** Nothing trains channel 2 in that phase, and its readout
   of growing features drifts: the validation NLL reached 3·10²⁴, then NaN after the switch.
2. **Why soft, not hard?** A hard clamp has no gradient outside its range; the soft one keeps a fading gradient, and
   measured it cost the direction nothing at the switch, against 12° for the hard one.
3. **What does early stopping select in the NLL phase?** The best validation NLL, so calibration as well as accuracy;
   on 1/16 that was the first NLL check.
4. **Why weight validation batches by cells?** So a batch of 30 cells does not count like one of 3,168.
5. **How long is an epoch of the 1/4 part on this Mac?** About 380 × 0.246 s ≈ 1.6 minutes for TCN-P, plus the
   validations: a product of measurements, to be confirmed by your first run.

## 10. References: watch, read, code

### Watch
- A. Karpathy, *Building makemore Part 3: Activations & Gradients, BatchNorm* (2022): watching the activations and
  gradients of a network as it trains. <https://karpathy.ai/zero-to-hero.html>.
- A. Ng, *Deep Learning Specialization*, Course 2 (*Improving Deep Neural Networks*): week 1 (regularisation, early
  stopping), week 2 (Adam, learning-rate decay). <https://www.coursera.org/learn/deep-neural-network>.
- A. Ng, Course 3 (*Structuring Machine Learning Projects*): train, dev and test, and when to stop.

### Read
- D. P. Kingma, J. Ba (2015). Adam: A method for stochastic optimization. *ICLR 2015*. arXiv:1412.6980.
- I. Loshchilov, F. Hutter (2019). Decoupled weight decay regularization. *ICLR 2019*. arXiv:1711.05101. AdamW,
  §3.1's probe.
- R. Pascanu, T. Mikolov, Y. Bengio (2013). On the difficulty of training recurrent neural networks. *ICML 2013*.
  Clipping by norm.
- L. Prechelt (1998). Early stopping — but when? In *Neural Networks: Tricks of the Trade*, Springer, LNCS 1524.
- L. N. Smith (2018). A disciplined approach to neural network hyper-parameters: Part 1. arXiv:1803.09820. Learning
  rate, batch size, the one-cycle policy (drill 1 of §4.4).
- M. Seitzer, A. Tavakoli, D. Antic, G. Martius (2022). On the pitfalls of heteroscedastic uncertainty estimation
  with probabilistic neural networks. *ICLR 2022*. Why a learned variance (here κ) can hurt the mean's learning, and
  ways to decouple them (drill 2 of §4.4).
- A. Karpathy (2019). *A Recipe for Training Neural Networks*. <https://karpathy.github.io/2019/04/25/recipe/>.
- I. Goodfellow, Y. Bengio, A. Courville (2016). *Deep Learning*. MIT Press. §7.8 (early stopping) and ch. 8
  (optimisation).
- M. Mitchell et al. (2019). Model cards for model reporting. *FAT\* 2019*. What a checkpoint's cfg and history feed.

### Code
- PyTorch: *Optimizing Model Parameters* (<https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html>),
  *Saving and Loading Models*, `torch.optim.AdamW`, `torch.nn.utils.clip_grad_norm_`, *Reproducibility*
  (<https://docs.pytorch.org/docs/stable/notes/randomness.html>), and `torch.utils.data` on multi-process loading.
- Python: `multiprocessing`, *Safe importing of main module*
  (<https://docs.python.org/3/library/multiprocessing.html>); `pathlib.PurePath.is_relative_to`.

## 11. What is next

**Before you leave:**
- `check_podtcn.py` to `check_train.py` print their expected outputs;
- `python -m pytest tests/test_model_kit.py -q` shows the overfit test passing;
- the 1/16 run's loss falls.

**Then the 1/4 run, and Lesson 8:** the wrapper and `score-model`. Ask for it in this format. Ask for a line-by-line
review of your `loss.py` and `train.py` whenever you like.

## 12. Verification notes

Run on 2026-11-27 with `.venv/bin/python` (torch 2.14.1, Apple M2 Pro), against scratch references in a scratch copy
of the package, with your committed `loader.py`. Nothing was written to `mesqsim/learn/`; the runs' checkpoints went
to a scratch folder.

- **The kit.** All of `tests/test_model_kit.py` gave 6 passed and 8 skipped; the skips need AMASS or the dataset
  variable. The overfit test's cos loss went from 0.8964 to below 0.09 (0.8 % of the start), and two CPU runs ended
  with identical weights.
- **The check scripts.** The six of §4 printed the outputs shown, and pass ruff.
- **The runs**, 1/16 part (30 sessions, 2,394 windows), 4 epochs (2 cos, 2 NLL), `val_every` 25, lr 10⁻³, AdamW with
  decay 0.01, clip 1.0, seed 0, `mps`:
  - **Raw `TCN(37)`, plain recipe.** The validation NLL was 3.028·10²⁴ at step 25 and 1.371·10¹⁰ at step 150. The
    loss was NaN at step 164. Wall time 75.9 s.
  - **Raw `TCN(37)`, κ fitted on the detached direction during the cos epochs.** The training loss was 1.329·10¹⁴ at
    step 25, and NaN at step 41.
  - **`torch.clamp` head, plain recipe.**
    - At step 175, the training loss was 69.79, the validation cos 0.6236, and the median 52.99°.
    - The best validation NLL was 2.033, and patience stopped the run at step 275.
  - **`PodTCN`, plain recipe:** the §5 table. Wall time 169.2 s.
  - **`PodTCN`, κ-fit.** Validation cos 0.5313 at step 150; the best validation NLL was 2.399.
  - **TCN-EVF, plain recipe:** §5. Wall time 200.5 s.
  - **TCN-EVF, κ-fit.** The best validation NLL was 2.112.
- **Timing.** The §3.5 table: a separate script, 75 training batches and two validations per network, timed with
  `perf_counter`.
- **Probes.**
  - AdamW against Adam: 0.999990 against 0.999000.
  - `clip_grad_norm_` returned 5.0.
  - The aliasing `state_dict`: True; the clone: False.
  - The patience demo stopped after check 6.
  - The learning-rate table of §4.4. At lr 3.0, the raw outputs reached 8.52·10²⁷, and 6 % of the last block's
    activations were exactly 0.
- **`soft_clamp`.** In float32 its gradient is 0.079 at 20, 7.45·10⁻⁴ at 40 and 6.79·10⁻⁶ at 60. tanh rounds to 1
  from z = 8.6644, that is above raw values of 77.15.
- **The two error messages of §4.2 and §4.5** come from this lesson's own first runs, which stopped on them.
