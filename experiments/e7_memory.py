"""E7: does memory beat more data for rare facts? Same E1 world, same 100M-token corpus.

Arms (all probed on exactly the same people as E1, via select_eval_sets):
  store      - a hand-written parser turns the corpus into a fact table; answer by lookup, or
               abstain if the fact is absent or contradictory. CPU only.
  retrieval  - a transformer trained from scratch whose context holds up to k documents found
               by searching the corpus for the person's name (never by checking the answer),
               with random distractor documents filling the remaining slots.
The weights-only arm is E1 itself (results/e1). Leak check: people never in the corpus (bucket
"0") must not be recalled above chance by any arm.
    python -m experiments.e7_memory --arm store --out results/e7/store_100M
    python -m experiments.e7_memory --arm retrieval --size 3M --k 3 --out results/e7/retrieval_3M_k3_s0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dc import factstore
from dc.model import GPTConfig, size_preset
from dc.synthworld import ATTRS, BOS, Corpus, World, WorldConfig
from dc.train import TrainConfig, train
from experiments.e1_synthworld import select_eval_sets

E1_SEQ = 256  # E1's sequence length; select_eval_sets must see the same value to draw the same people


def setup(tokens: float):
    world = World(WorldConfig(n_people=100_000, zipf_s=1.2, seed=0))
    corpus = Corpus(world, int(tokens), seed=1)
    _, _, probes = select_eval_sets(world, corpus, E1_SEQ)
    return world, corpus, probes


def truth_tokens(world: World, p: int, a: int) -> tuple[int, ...]:
    return tuple(int(world.value_ids[a][j][world.values[a][p, j]]) for j in range(len(world.value_ids[a])))


def run_store(world, corpus, probes, out: Path) -> dict:
    t0 = time.time()
    fs = factstore.build(world, corpus)
    res = {"arm": "store", "corpus_tokens": corpus.n_docs * world.doc_len, "parser_bits": factstore.parser_bits(),
           "facts_stored": len(fs.facts), "build_s": time.time() - t0}
    for name, people in probes.items():
        right = answered = 0
        for p in people:
            for a in range(len(ATTRS)):
                prompt, _, _ = world.probe(int(p), a)
                v = fs.lookup(int(prompt[1]), int(prompt[2]), a)
                answered += v is not None
                right += v == truth_tokens(world, int(p), a)
        n = len(people) * len(ATTRS)
        res[f"recall_{name}"] = right / n
        res[f"answered_{name}"] = answered / n
        res[f"wrong_answer_{name}"] = (answered - right) / n
    return res


class RetrievalBatcher:
    """Sequences of [k retrieved-or-distractor docs][target doc]; loss only on the target doc."""

    def __init__(self, world, corpus, fs, k: int, seed: int):
        self.w, self.c, self.fs, self.k = world, corpus, fs, k
        self.rng = np.random.default_rng(seed)
        self.L = (k + 1) * world.doc_len

    def context(self, name: tuple[int, int], exclude: int | None) -> list[np.ndarray]:
        hits = [i for i in self.fs.docs_by_name.get(name, []) if i != exclude]
        if len(hits) > self.k:
            hits = list(self.rng.choice(hits, self.k, replace=False))
        docs = [self.c.doc(int(i)) for i in hits]
        while len(docs) < self.k:  # distractors: random documents about other people
            j = int(self.rng.integers(self.c.n_docs))
            d = self.c.doc(j)
            if (int(d[1]), int(d[2])) != name:
                docs.append(d)
        order = self.rng.permutation(len(docs))
        return [docs[o] for o in order]

    def __call__(self, b: int, device: str):
        x = np.empty((b, self.L), dtype=np.int64)
        y = np.full((b, self.L), -100, dtype=np.int64)
        ctx_len = self.k * self.w.doc_len
        for r in range(b):
            i = int(self.rng.integers(self.c.n_docs))
            d = self.c.doc(i)
            x[r] = np.concatenate(self.context((int(d[1]), int(d[2])), exclude=i) + [d])
            y[r, ctx_len:-1] = x[r, ctx_len + 1:]  # predict the target doc's tokens after its BOS
        y[y == BOS] = -100
        return torch.from_numpy(x[:, :-1].copy()).to(device), torch.from_numpy(y[:, :-1].copy()).to(device)


@torch.no_grad()
def retrieval_recall(model, world, batcher: RetrievalBatcher, people, device, bs: int = 256) -> float:
    ok_all = []
    for a in range(len(ATTRS)):
        for s in range(0, len(people), bs):
            group = people[s:s + bs]
            rows, truths = [], []
            for p in group:
                prompt, _, truth = world.probe(int(p), a)
                ctx = batcher.context((int(prompt[1]), int(prompt[2])), exclude=None)
                rows.append(np.concatenate(ctx + [prompt])); truths.append(truth)
            x = torch.tensor(np.stack(rows), device=device)
            ok = torch.ones(len(group), dtype=torch.bool, device=device)
            for j, cand in enumerate(world.value_ids[a]):
                logits = model(x)[:, -1, :].float()
                cand_t = torch.tensor(cand, device=device)
                pick = logits[:, cand_t].argmax(-1)
                tj = torch.tensor([t[j] for t in truths], device=device)
                ok &= pick == tj
                x = torch.cat([x, cand_t[tj].unsqueeze(1)], 1)
            ok_all.append(ok.float().cpu())
    return float(torch.cat(ok_all).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["store", "retrieval"], required=True)
    ap.add_argument("--tokens", type=float, default=100e6)
    ap.add_argument("--size", default="3M")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=1.0, help="passes over the target documents")
    ap.add_argument("--max_steps", type=int, default=None, help="cap, for smoke tests only")
    ap.add_argument("--n_probe", type=int, default=None, help="probe subset, for smoke tests only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "DONE").exists():
        raise SystemExit(f"{out} is a finished run; refusing to overwrite it")
    out.mkdir(parents=True, exist_ok=True)

    world, corpus, probes = setup(args.tokens)
    if args.n_probe:
        probes = {k: v[: args.n_probe] for k, v in probes.items()}
    base = {"experiment": "e7", "corpus_tokens": corpus.n_docs * world.doc_len, "seed": args.seed,
            "probe_counts": {k: int(len(v)) for k, v in probes.items()}}

    if args.arm == "store":
        res = {**base, **run_store(world, corpus, probes, out)}
        (out / "result.json").write_text(json.dumps(res, indent=2))
        (out / "DONE").write_text("{}")
        print(json.dumps(res))
        return

    fs = factstore.build(world, corpus)
    batcher = RetrievalBatcher(world, corpus, fs, args.k, seed=args.seed + 11)
    eval_batcher = RetrievalBatcher(world, corpus, fs, args.k, seed=4321)
    steps = int(args.epochs * corpus.n_docs // args.batch)
    if args.max_steps:
        steps = min(steps, args.max_steps)

    def evaluate(model, device):
        return {f"recall_{n}": retrieval_recall(model, world, eval_batcher, p, device) for n, p in probes.items()}

    mcfg = GPTConfig(vocab_size=world.vocab_size, seq_len=batcher.L - 1, **size_preset(args.size))
    tcfg = TrainConfig(batch_size=args.batch, lr=1e-3, max_steps=steps, warmup_steps=min(200, steps // 10),
                       eval_every=max(1, steps // 5), compile=args.compile, seed=args.seed,
                       extra={**base, "arm": "retrieval", "size": args.size, "k": args.k, "epochs": args.epochs})
    train(mcfg, tcfg, batcher, out, evaluate=evaluate)
    last = [json.loads(l) for l in open(out / "metrics.jsonl") if "recall_" in l][-1]
    res = {**base, "arm": "retrieval", "size": args.size, "k": args.k, "steps": steps,
           "parser_bits": factstore.parser_bits(), **{k: v for k, v in last.items() if k.startswith("recall_")}}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
