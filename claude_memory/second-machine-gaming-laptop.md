---
name: second-machine-gaming-laptop
description: "Danyal's RTX 3080 laptop (Windows) took over the full training and the paper on 2026-11-29; code moved by zip, pushed from there"
metadata:
  node_type: memory
  type: project
  originSessionId: 64b26f9f-6c3f-4ea9-8a2b-9daeb0d4335d
  modified: 2026-11-29T17:15:18.713Z
---

Danyal's gaming laptop: Intel Core i7-11800H, 32 GB DDR4, 1 TB SSD, NVIDIA RTX 3080 Laptop 16 GB (presumably Windows
11). On 2026-11-29 Danyal moved the model training and the paper there.

**Why:** the Mac (M2 Pro) was too slow for the full runs. Two runs in parallel took 0.52 and 0.66 s per step. On
battery overnight its GPU throttled about 7× and the Mac slept. Git on the Mac was also blocked by the Xcode licence
prompt, and Danyal has no sudo there to accept it.

**How it was moved:**
- **The archive.** `~/Desktop/ml_mesquite_full_2026-11-29.zip` holds the whole repository with `.git`, plus
  `final_paper/` and `WORKLOG.local.md`. Those two stay git-excluded through `.git/info/exclude`, which travels
  inside `.git`. The archive also carries `claude_memory/` (these notes) and no `.venv`.
- **The push.** The laptop commits the new model code on the branch `s3-models-training` and pushes it.
- **The data.** `twin_v1` is copied separately, never through git or the cloud (the AMASS licence).

**How to apply:**
- **Training there:** `scripts/train_tcnp.py --device cuda --persistent --workers 6`, with the final protocol: 24
  epochs, a peak learning rate of 5e-4 with cosine decay, and `--select nll_scaled`.
- **Setup:** CUDA torch from pytorch.org; AC power, no sleep.
- **Results** come back through `docs/step_3/results/` on that branch.
- **The paper** continues there, and is still never committed or pushed ([[paper-kept-local]]).
- **The Mac's own runs** of 2026-11-29 08:27 were left running as a backup.

Related: [[long-runs-on-this-mac]].
