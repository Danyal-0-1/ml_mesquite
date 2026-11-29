"""The split check of the Step 3 model runs: the models never see validation or test data while training.

Independent of the training code, except for ``WindowDataset`` itself (whose windows are being checked). Reads only
``index.parquet`` (no label, no HDF5 payload). Run from the repository root, with ``MESQ_OUTPUT_DIR`` set:

    python docs/step_3/results/logs/split_check.py > docs/step_3/results/logs/split_check.txt
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from mesqsim.learn.loader import WindowDataset  # noqa: E402

SPLITS = ("train", "val", "test")
EXPECTED_SUBJECTS = {"train": 173, "val": 37, "test": 36}
EXPECTED_WINDOWS = {"train": 54_153, "val": 9_400}
LABEL_TOKENS = ("targets", "y_eps", "y_delta", "valid_eps", "read_targets")

root = Path(os.environ.get("MESQ_OUTPUT_DIR", REPO / "outputs")) / "datasets" / "twin_v1"
ix = pd.read_parquet(root / "index.parquet", columns=["id", "split", "subset", "subject", "shard"])
ix["key"] = ix["subset"] + "/" + ix["subject"]
subjects = {s: set(ix.loc[ix["split"] == s, "key"]) for s in SPLITS}
split_of = dict(zip(ix["id"], ix["split"], strict=True))
checks: list[tuple[str, bool]] = []

print(f"dataset: twin_v1, {len(ix)} sessions in index.parquet")
print("sessions per split:", ix["split"].value_counts().reindex(SPLITS).to_dict())
print("subjects per split (keyed subset/subject):", {s: len(v) for s, v in subjects.items()})
checks.append(("subjects 173 / 37 / 36", {s: len(v) for s, v in subjects.items()} == EXPECTED_SUBJECTS))
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    both = len(subjects[a] & subjects[b])
    print(f"subjects in both {a} and {b}: {both}")
    checks.append((f"no subject in both {a} and {b}", both == 0))
two = int((ix.groupby("shard")["split"].nunique() > 1).sum())
print(f"HDF5 shards: {ix['shard'].nunique()}; shards holding sessions of two splits: {two}")
checks.append(("no shard holds two splits", two == 0))

datasets = {s: WindowDataset(root, s) for s in ("train", "val")}
for s, ds in datasets.items():
    by_split = pd.Series([split_of[w.session_id] for w in ds.windows]).value_counts().to_dict()
    print(f"{ds}: windows by the split of their session: {by_split}")
    n_ok = len(ds) == EXPECTED_WINDOWS[s]
    checks.append((f"WindowDataset(root, {s!r}) yields {EXPECTED_WINDOWS[s]:,} windows", n_ok))
    checks.append((f"every {s} window comes from a {s} session", by_split == {s: len(ds)}))
train_sessions = {w.session_id for w in datasets["train"].windows}
val_sessions = {w.session_id for w in datasets["val"].windows}
print(f"sessions shared by the train and val loaders: {len(train_sessions & val_sessions)}")
checks.append(("no session in both loaders", not train_sessions & val_sessions))

keep = np.sort(np.random.default_rng(0).choice(9400, 1000, replace=False))
fixed = [datasets["val"].windows[i].session_id for i in keep]
by_split = pd.Series([split_of[sid] for sid in fixed]).value_counts().to_dict()
print(f"the 1,000 fixed validation windows: {len(set(keep))} distinct, from {len(set(fixed))} sessions; "
      f"by split: {by_split}")
checks.append(("the 1,000 fixed validation windows are validation windows", by_split == {"val": 1000}))

for f in ("mesqsim/learn/models.py", "mesqsim/learn/loss.py"):
    text = (REPO / f).read_text(encoding="utf-8")
    hits = {t: len(re.findall(rf"\b{t}\b", text)) for t in LABEL_TOKENS}
    print(f"{f}: mentions of {', '.join(LABEL_TOKENS)}: {hits}")
    checks.append((f"{f} never mentions a label", not any(hits.values())))

print()
for what, ok in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {what}")
print(f"\nsplit check: {'all ' + str(len(checks)) + ' checks pass' if all(ok for _, ok in checks) else 'FAILED'}")
sys.exit(0 if all(ok for _, ok in checks) else 1)
