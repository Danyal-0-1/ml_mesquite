"""Train TCN-P (``--model tcnp``) or TCN-EVF (``--model evf``) on twin_v1 (LESSON_7_THE_TRAINING_LOOP.md §4.5).

Train on the training split (or one of its nested parts) only; validate on 1,000 fixed validation windows; never open
the test split. Run it detached, from the repository root, for example:

    nohup python scripts/train_tcnp.py --model tcnp --part 1 > ../mesquite_work/outputs/models/tcnp.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from mesqsim.learn.loader import WindowDataset, collate  # noqa: E402
from mesqsim.learn.models import build_network  # noqa: E402
from mesqsim.learn.train import train  # noqa: E402
from mesqsim.paths import REPO_ROOT, output_dir  # noqa: E402

VAL_WINDOWS = 1000  # assumption: configs/twin.yaml, learning: comments
LOADER_TIMEOUT_S = 300  # a batch that does not arrive in 5 minutes is an error, not a silent hang


class TorchBatches:
    """A DataLoader that survives a lost batch, with its length.

    On this Mac a worker's batch crosses to the main process through torch's shared-memory manager. Under memory
    pressure its connection once timed out (2026-11-28); multiprocessing's feeder thread then drops the batch and
    the main process waits forever. With ``timeout`` set, the DataLoader raises instead; this wrapper then ends the
    epoch early, logs it, and the next epoch starts with fresh workers (``persistent_workers=False``)."""

    def __init__(self, loader: DataLoader, name: str) -> None:
        self.loader, self.name, self.lost = loader, name, 0

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        it = iter(self.loader)
        while True:
            try:
                batch = next(it)
            except StopIteration:
                return
            except RuntimeError as e:
                if "timed out" not in str(e):
                    raise
                self.lost += 1
                print(f"WARNING {self.name} loader: {e}; the epoch ends early (lost so far: {self.lost})", flush=True)
                return
            yield batch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=("tcnp", "evf"), default="tcnp")
    p.add_argument("--part", type=int, default=1, help="train on the 1/part share of the training subjects")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--cos-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--schedule", choices=("none", "cosine"), default="none")
    p.add_argument("--warmup", type=int, default=0, help="warm-up steps of the cosine schedule")
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-hours", type=float, default=None, help="stop after this much wall-clock time")
    p.add_argument("--select", choices=("nll", "nll_scaled", "median"), default="nll",
                   help="what the NLL phase keeps the best weights by (mesqsim.learn.train.SELECT)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--persistent", action="store_true",
                   help="keep the data workers between epochs and checks (recommended on CUDA; off on the Mac)")
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast for the forward pass; losses in float32")
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tag", default="", help="appended to the run's name")
    p.add_argument("--out", type=Path, default=output_dir() / "models")
    a = p.parse_args()

    root = output_dir() / "datasets" / "twin_v1"
    train_ds = WindowDataset(root, "train", part=None if a.part == 1 else a.part)
    val_ds = WindowDataset(root, "val")
    keep = np.sort(np.random.default_rng(0).choice(len(val_ds), VAL_WINDOWS, replace=False)).tolist()
    assert not set(train_ds.shard_of) & set(val_ds.shard_of), "a session in both splits"
    if a.device.startswith("cuda"):  # fixed shapes: let cuDNN pick its fastest kernels; TF32 on Ampere and later
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    common = {"batch_size": 32, "collate_fn": collate, "num_workers": a.workers,
              "persistent_workers": a.persistent and a.workers > 0, "pin_memory": a.device.startswith("cuda"),
              "timeout": LOADER_TIMEOUT_S if a.workers > 0 else 0}
    train_loader = TorchBatches(DataLoader(train_ds, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                                           **common), "train")
    val_loader = TorchBatches(DataLoader(Subset(val_ds, keep), shuffle=False, **common), "val")

    torch.manual_seed(a.seed)
    model = build_network(a.model)
    name = f"{a.model}_part{a.part}_seed{a.seed}{a.tag}"
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:  # no git on this machine
        commit = ""
    cfg = {"epochs": a.epochs, "cos_epochs": a.cos_epochs, "lr": a.lr, "seed": a.seed, "device": a.device,
           "val_every": a.val_every, "patience": a.patience, "schedule": None if a.schedule == "none" else a.schedule,
           "warmup_steps": a.warmup, "max_hours": a.max_hours, "select": a.select, "amp": a.amp,
           "save_to": str(a.out / f"{name}.pt"),
           "verbose": True, "model": a.model, "part": a.part, "train_windows": len(train_ds),
           "train_sessions": len(train_ds.shard_of), "val_windows": len(keep), "commit": commit,
           "torch": str(torch.__version__), "python": platform.python_version()}
    print(train_ds, val_ds, f"validation on {len(keep)} fixed windows", json.dumps(cfg), sep="\n", flush=True)
    history = train(model, train_loader, val_loader, cfg)
    (a.out / f"{name}.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    last = history[-1]
    print(f"done: {len(history)} checks; kept the best {last['phase']} loss, {last['best']:.4f}", flush=True)


if __name__ == "__main__":
    main()
