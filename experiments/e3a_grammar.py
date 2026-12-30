"""E3a: in-distribution data scaling on a compositional grammar, transformer vs structured learner.

Fits the data exponent beta for each learner (Conjecture A). Usage:
    python -m experiments.e3a_grammar --learner transformer --K K2 --D 1000 --seed 0 --out results/e3a/...
    python -m experiments.e3a_grammar --learner structured  --K K2 --D 1000 --seed 0 --out results/e3a/...
Writes result.json (test exact-match accuracy, K in bits, prior size) and DONE.
For the transformer, metrics.jsonl holds val and test accuracy at each evaluation; the
reported test accuracy is the one at the best validation accuracy.
"""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from dc import grammar as G
from dc.model import GPTConfig, size_preset
from dc.train import TrainConfig, train

SEQ = 40
N_TEST, N_VAL = 2000, 500


def encode(data, g: G.Grammar):
    x = torch.full((len(data), SEQ), G.PAD, dtype=torch.long)
    y = torch.full((len(data), SEQ), -100, dtype=torch.long)
    for i, (inp, out) in enumerate(data):
        s = list(inp) + [G.SEP] + list(out) + [G.EOS]
        x[i, :len(s)] = torch.tensor(s)
        y[i, len(inp):len(s) - 1] = torch.tensor(s[len(inp) + 1:])  # predict output and EOS after SEP
    return x[:, :-1], y[:, :-1]


@torch.no_grad()
def exact_match(model, x, y, device, bs: int = 512) -> float:
    """Teacher-forced argmax exact match, which equals greedy-decoding exact match."""
    ok = []
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(device), y[i:i + bs].to(device)
        pred = model(xb).argmax(-1)
        mask = yb != -100
        ok.append(((pred == yb) | ~mask).all(-1).float().cpu())
    return float(torch.cat(ok).mean())


def prior_bits() -> int:
    """Compressed size, in bits, of the source code that defines the structured learner's prior."""
    src = inspect.getsource(G).encode()
    return 8 * len(gzip.compress(src, 9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", choices=["transformer", "structured", "active"], required=True)
    ap.add_argument("--K", default="K2", choices=list(G.PRESETS))
    ap.add_argument("--D", type=int, required=True, help="training examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", default="3M")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max_steps", type=int, default=30000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "DONE").exists():
        raise SystemExit(f"{out} is a finished run; refusing to overwrite it")
    out.mkdir(parents=True, exist_ok=True)

    cfg = G.PRESETS[args.K]
    g = G.Grammar(G.GrammarConfig(**{**cfg.__dict__, "seed": 0}))  # one fixed grammar per K
    test = g.dataset(N_TEST, seed=10_000)
    val = g.dataset(N_VAL, seed=20_000)
    held = {x for x, _ in test} | {x for x, _ in val}
    train_data = g.dataset(args.D, seed=args.seed, exclude=held)
    base = {"experiment": "e3a", "learner": args.learner, "K": args.K, "K_bits": g.description_bits(),
            "D": args.D, "D_actual": len(train_data), "seed": args.seed}

    if args.learner in ("structured", "active"):
        if args.learner == "structured":
            sl = G.StructuredLearner(g, seed=args.seed).fit(train_data)
        else:  # E6: same prior, but the learner picks its own D inputs
            sl = G.ActiveStructuredLearner(g, seed=args.seed).fit_active(args.D)
            base = {**base, "experiment": "e6", "D_actual": len(sl.queries)}
        res = {**base, "test_acc": sl.accuracy(test), "val_acc": sl.accuracy(val), "prior_bits": prior_bits(),
               "pretraining_tokens": 0}
        (out / "result.json").write_text(json.dumps(res, indent=2))
        (out / "DONE").write_text("{}")
        print(json.dumps(res))
        return

    xtr, ytr = encode(train_data, g)
    xte, yte = encode(test, g)
    xva, yva = encode(val, g)
    rng = np.random.default_rng(args.seed + 7)

    def get_batch(b, device):
        i = torch.from_numpy(rng.integers(0, len(xtr), b))
        return xtr[i].to(device), ytr[i].to(device)

    def evaluate(model, device):
        return {"val_acc": exact_match(model, xva, yva, device), "test_acc": exact_match(model, xte, yte, device),
                "train_acc": exact_match(model, xtr[:2000], ytr[:2000], device)}

    steps = int(min(args.max_steps, max(2000, 40 * args.D // args.batch)))
    mcfg = GPTConfig(vocab_size=g.vocab_size, seq_len=SEQ - 1, **size_preset(args.size))
    tcfg = TrainConfig(batch_size=args.batch, lr=1e-3, max_steps=steps, warmup_steps=200,
                       eval_every=max(100, steps // 30), compile=args.compile, seed=args.seed, extra=base)
    train(mcfg, tcfg, get_batch, out, evaluate=evaluate)
    rows = [json.loads(l) for l in open(out / "metrics.jsonl") if "val_acc" in l]
    best = max(rows, key=lambda r: (r["val_acc"], r["step"]))
    res = {**base, "test_acc": best["test_acc"], "val_acc": best["val_acc"], "best_step": best["step"],
           "steps": steps, "size": args.size, "prior_bits": 0, "pretraining_tokens": 0}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
