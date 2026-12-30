"""E1: synthetic world with known entropy and Zipf-distributed facts.

Tests Theorem 1 (loss floor), Theorem 4 (rare-fact floor) and Corollary 2 (cost of approaching
the floor). Usage:
    python -m experiments.e1_synthworld --size 10M --tokens 100e6 --out results/e1/10M_100M
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dc.model import GPTConfig, size_preset
from dc.synthworld import ATTRS, Corpus, World, WorldConfig
from dc.train import TrainConfig, masked_loss, train

BUCKETS = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 10**12)]


def bucket_name(lo: int, hi: int) -> str:
    return f"{lo}" if lo == hi else (f"{lo}+" if hi > 10**9 else f"{lo}-{hi}")


@torch.no_grad()
def recall(model, world: World, corpus: Corpus, people: np.ndarray, device: str) -> np.ndarray:
    """1 if the model's greedy answer for every value token of an attribute is right, per (person, attr)."""
    out = np.zeros((len(people), len(ATTRS)), dtype=np.int8)
    for a in range(len(ATTRS)):
        prompts, truths = [], []
        for p in people:
            prompt, cands, truth = world.probe(int(p), a)
            prompts.append(prompt); truths.append(truth)
        x = torch.tensor(np.stack(prompts), device=device)
        ok = torch.ones(len(people), dtype=torch.bool, device=device)
        for j, cand in enumerate(world.value_ids[a]):
            logits = model(x)[:, -1, :].float()
            cand_t = torch.tensor(cand, device=device)
            pick = logits[:, cand_t].argmax(-1)
            true_j = torch.tensor([t[j] for t in truths], device=device)
            ok &= pick == true_j
            x = torch.cat([x, cand_t[true_j].unsqueeze(1)], 1)  # teacher-force the true token
        out[:, a] = ok.cpu().numpy()
    return out


def select_eval_sets(world: World, corpus: Corpus, seq_len: int, n_eval_batches: int = 8, n_probe: int = 2000):
    """Held-out loss batches and probe people per frequency bucket. E7 reuses this to probe the
    same people as E1, so the order of random draws here must not change."""
    rng = np.random.default_rng(1234)
    fresh = [corpus.batch(16, seq_len, rng, "cpu", fresh=True) for _ in range(n_eval_batches)]
    seen = [corpus.batch(16, seq_len, rng, "cpu") for _ in range(n_eval_batches)]
    # Probe people per frequency bucket, plus people drawn from the true distribution.
    probes = {}
    for lo, hi in BUCKETS:
        idx = np.where((corpus.counts >= lo) & (corpus.counts <= hi))[0]
        if len(idx):
            probes[bucket_name(lo, hi)] = rng.choice(idx, min(n_probe, len(idx)), replace=False)
    probes["true_dist"] = world.sample_people(n_probe, rng)
    return fresh, seen, probes


def make_eval(world: World, corpus: Corpus, seq_len: int, n_eval_batches: int = 8, n_probe: int = 2000):
    fresh, seen, probes = select_eval_sets(world, corpus, seq_len, n_eval_batches, n_probe)

    def evaluate(model, device):
        def avg(batches):
            return float(np.mean([float(masked_loss(model(x.to(device)), y.to(device))) for x, y in batches]))
        m = {"loss_fresh": avg(fresh), "loss_train_docs": avg(seen)}
        for name, people in probes.items():
            m[f"recall_{name}"] = float(recall(model, world, corpus, people, device).mean())
        return m

    return evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="10M")
    ap.add_argument("--tokens", type=float, default=100e6, help="unique corpus size in tokens")
    ap.add_argument("--train_tokens", type=float, default=None, help="tokens to train on (default: one epoch)")
    ap.add_argument("--n_people", type=int, default=100_000)
    ap.add_argument("--zipf", type=float, default=1.2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    world = World(WorldConfig(n_people=args.n_people, zipf_s=args.zipf, seed=0))
    corpus = Corpus(world, int(args.tokens), seed=1)
    seq_len = (256 // world.doc_len) * world.doc_len
    train_tokens = args.train_tokens or corpus.n_docs * world.doc_len
    tokens_per_step = args.batch * (seq_len - 1)
    steps = max(10, int(train_tokens // tokens_per_step))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.json").write_text(json.dumps({
        "vocab_size": world.vocab_size, "doc_len": world.doc_len,
        "true_entropy_per_token": world.true_entropy_per_token(),
        "corpus_floor_per_token": world.corpus_floor_per_token(corpus.counts),
        "once_seen_fraction": corpus.once_seen_fraction(),
        "unseen_mass": float(world.p_person[corpus.counts == 0].sum()),
        "n_docs": corpus.n_docs, "corpus_tokens": corpus.n_docs * world.doc_len,
        "people_seen": int((corpus.counts > 0).sum()),
    }, indent=2))

    rng = np.random.default_rng(args.seed + 99)
    mcfg = GPTConfig(vocab_size=world.vocab_size, seq_len=seq_len, **size_preset(args.size))
    tcfg = TrainConfig(batch_size=args.batch, lr=args.lr, max_steps=steps, warmup_steps=min(200, steps // 10),
                       eval_every=max(1, steps // 10), compile=args.compile, seed=args.seed,
                       extra={"experiment": "e1", "size": args.size, "corpus_tokens": args.tokens})
    train(mcfg, tcfg, lambda b, d: corpus.batch(b, seq_len, rng, d), out,
          evaluate=make_eval(world, corpus, seq_len))


if __name__ == "__main__":
    main()
