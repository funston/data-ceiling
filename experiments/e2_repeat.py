"""E2: data-constrained training on real text by repeating a fixed unique set for R epochs.

Trains on the first U unique tokens of data/fineweb_edu/train.bin for R epochs (total U*R
tokens) and reports held-out loss. Tests whether repeated data stops lowering the loss, as
measured by Muennighoff et al. (2023), at small scale.
    python -m experiments.e2_repeat --size 70M --unique 100e6 --epochs 4 --out results/e2/70M_U100M_R4_s0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dc.model import GPTConfig, size_preset
from dc.train import TrainConfig, masked_loss, train

VOCAB = 50304  # GPT-2's 50257 rounded up for speed


def windows(data: np.ndarray, seq_len: int, rng: np.random.Generator, n: int, device: str):
    """n random windows of seq_len+1 tokens from data, as (inputs, targets)."""
    i = rng.integers(0, len(data) - seq_len - 1, n)
    w = torch.from_numpy(np.stack([data[j:j + seq_len + 1].astype(np.int64) for j in i]))
    return w[:, :-1].to(device), w[:, 1:].to(device)


class EpochSampler:
    """Visits every non-overlapping window of the unique set once per epoch, in a fresh order."""

    def __init__(self, data: np.ndarray, seq_len: int, seed: int):
        self.data, self.seq_len = data, seq_len
        self.n_win = (len(data) - 1) // seq_len
        self.rng = np.random.default_rng(seed)
        self.order, self.pos, self.epoch = self.rng.permutation(self.n_win), 0, 0

    def __call__(self, b: int, device: str):
        idx = []
        while len(idx) < b:
            if self.pos == self.n_win:
                self.order, self.pos, self.epoch = self.rng.permutation(self.n_win), 0, self.epoch + 1
            idx.append(self.order[self.pos]); self.pos += 1
        s = self.seq_len
        w = torch.from_numpy(np.stack([self.data[j * s:j * s + s + 1].astype(np.int64) for j in idx]))
        return w[:, :-1].to(device), w[:, 1:].to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="70M")
    ap.add_argument("--unique", type=float, required=True, help="unique training tokens U")
    ap.add_argument("--epochs", type=float, required=True, help="epochs R; total tokens = U * R")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/fineweb_edu")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from experiments.prep_fineweb import check
    problems = check(Path(args.data))
    if problems:
        raise SystemExit("prepared data incomplete, rerun experiments.prep_fineweb: " + "; ".join(problems))
    train_all = np.memmap(Path(args.data) / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(Path(args.data) / "val.bin", dtype=np.uint16, mode="r")
    if int(args.unique) > len(train_all):
        raise SystemExit(f"need {int(args.unique)} unique tokens, have {len(train_all)}")
    unique = np.asarray(train_all[: int(args.unique)])
    sampler = EpochSampler(unique, args.seq_len, args.seed)
    steps = max(10, int(args.unique * args.epochs // (args.batch * args.seq_len)))
    val_batches = [windows(val, args.seq_len, np.random.default_rng(7 + k), 16, "cpu") for k in range(20)]

    def evaluate(model, device):
        l = [float(masked_loss(model(x.to(device)), y.to(device))) for x, y in val_batches]
        return {"loss_val": float(np.mean(l)), "epoch": sampler.epoch}

    mcfg = GPTConfig(vocab_size=VOCAB, seq_len=args.seq_len, **size_preset(args.size))
    tcfg = TrainConfig(batch_size=args.batch, lr=args.lr, max_steps=steps, warmup_steps=min(500, steps // 10),
                       eval_every=max(1, steps // 20), compile=args.compile, seed=args.seed,
                       extra={"experiment": "e2", "size": args.size, "unique_tokens": args.unique,
                              "epochs": args.epochs})
    train(mcfg, tcfg, sampler, Path(args.out), evaluate=evaluate)


if __name__ == "__main__":
    main()
