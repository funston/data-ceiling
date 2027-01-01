"""E9: separated parts against one network, on questions that need two facts.

Protocol and pass marks: protocols/e9_twohop.md (committed before any run).

Arms, all on E1's world and 100M-token biography corpus plus company and question documents:
  store        - the separated system: parse the corpus into a store, mine the question's
                 relation path from the training questions, answer held-out people by
                 following it, or abstain. CPU only.
  transformer  - a transformer trained from scratch on the mixture; --cot trains it to write the
                 bridge company before the city.

    python -m experiments.e9_twohop --arm store --n_q 100 --out results/e9/store_q100
    python -m experiments.e9_twohop --arm transformer --size 10M --n_q 1000 --out results/e9/tf_10M_q1000_s0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dc.model import GPTConfig, size_preset
from dc.synthworld import BOS, Corpus, World, WorldConfig
from dc.train import TrainConfig, train
from dc.twohop import (EMPLOYER, Mixture, TripleStore, TwoHopWorld, follow, mine_rule, prior_bits,
                       split_people, store_bits)
from experiments.e1_synthworld import BUCKETS, bucket_name

SEQ = 256


def setup(tokens: float, n_q: int, seed: int = 0):
    world = World(WorldConfig(n_people=100_000, zipf_s=1.2, seed=0))
    corpus = Corpus(world, int(tokens), seed=1)
    th = TwoHopWorld(world)
    split = split_people(corpus, n_q, seed=seed)
    return world, corpus, th, split


def probe_sets(corpus: Corpus, split, n_probe: int = 2000) -> dict[str, np.ndarray]:
    """Held-out people by how often their biography appears, plus people with questions ("train").
    Drawn with a fixed seed from the held-out set, which does not depend on n_q."""
    rng = np.random.default_rng(4321)
    counts = corpus.counts[split.heldout]
    out = {}
    for lo, hi in BUCKETS:
        idx = split.heldout[(counts >= lo) & (counts <= hi)]
        if len(idx):
            out[f"heldout_{bucket_name(lo, hi)}"] = rng.choice(idx, min(n_probe, len(idx)), replace=False)
    if len(split.train_people):
        out["train"] = split.train_people[: n_probe]
    return out


def run_store(world, corpus, th, split, probes) -> dict:
    t0 = time.time()
    entities = {int(t) for t in world.first_ids} | {int(t) for t in world.last_ids} | {int(t) for t in th.companies}
    markers = {int(m) for m in world.marker_ids} | {th.hq_marker}
    store = TripleStore(entities, markers)
    for i in range(corpus.n_docs):
        store.add_doc(corpus.doc(i))
    for c, j in th.company_pool:
        store.add_doc(th.company_doc(c, j))
    # Training questions, parsed from their documents like everything else: subject, then Q, then answer.
    examples = []
    for p in split.train_people:
        d = [int(t) for t in th.question_doc(int(p), cot=False)]
        q = d.index(th.q_marker)
        examples.append((tuple(d[1:q]), d[-2]))
    mined = mine_rule(store, examples)
    res = {"arm": "store", "build_s": time.time() - t0, "prior_bits": prior_bits(),
           "store_entries": store.entries(), "store_bits": store_bits(store, th.vocab_size),
           "n_q": len(examples)}
    if mined is None:
        res["rule"] = None
    else:
        rule, sup, preds, conf = mined
        res.update(rule=[int(m) for m in rule], rule_support=sup, rule_predictions=preds,
                   rule_confidence=conf,
                   rule_is_employer_then_hq=list(rule) == [int(world.marker_ids[EMPLOYER]), th.hq_marker])
    for name, people in probes.items():
        right = answered = 0
        for p in people:
            got = None
            if mined is not None:
                got = follow(store, tuple(int(t) for t in world.names[p]), mined[0])
            answered += got is not None
            right += got == int(th.cities[th.answer(int(p))])
        res[f"acc_{name}"] = right / len(people)
        res[f"answered_{name}"] = answered / len(people)
    return res


@torch.no_grad()
def twohop_accuracy(model, world, th, people, cot: bool, device: str, bs: int = 512) -> dict:
    """Greedy answer among city tokens (after, with cot, the model's own choice of company)."""
    cities = torch.tensor(th.cities, device=device)
    companies = torch.tensor(th.companies, device=device)
    right = bridge = hq_given_bridge = 0
    for s in range(0, len(people), bs):
        group = people[s:s + bs]
        x = torch.tensor([[BOS, *[int(t) for t in world.names[p]], th.q_marker] for p in group], device=device)
        truth = torch.tensor([th.answer(int(p)) for p in group], device=device)
        if cot:
            pick_c = model(x)[:, -1, :].float()[:, companies].argmax(-1)
            emp = torch.tensor([th.employer(int(p)) for p in group], device=device)
            bridge += int((pick_c == emp).sum())
            x = torch.cat([x, companies[pick_c].unsqueeze(1)], 1)
        pick = model(x)[:, -1, :].float()[:, cities].argmax(-1)
        right += int((pick == truth).sum())
        if cot:
            hq_given_bridge += int(((pick == truth) & (pick_c == emp)).sum())
    n = len(people)
    out = {"acc": right / n}
    if cot:
        out.update(bridge_acc=bridge / n, acc_with_right_bridge=hq_given_bridge / n)
    return out


@torch.no_grad()
def employer_recall(model, world, people, device: str, bs: int = 512) -> float:
    """One-hop recall of the employer from the biography format (E1's probe, template 0)."""
    cand = torch.tensor(world.value_ids[EMPLOYER][0], device=device)
    ok = 0
    for s in range(0, len(people), bs):
        group = people[s:s + bs]
        x = torch.tensor(np.stack([world.probe(int(p), EMPLOYER)[0] for p in group]), device=device)
        pick = model(x)[:, -1, :].float()[:, cand].argmax(-1)
        truth = torch.tensor([int(world.values[EMPLOYER][p, 0]) for p in group], device=device)
        ok += int((pick == truth).sum())
    return ok / len(people)


@torch.no_grad()
def hq_recall(model, th, device: str) -> float:
    """One-hop recall of each company's headquarters from the company-document format."""
    x = torch.tensor(np.stack([th.company_doc(c, 0)[:-3] for c in range(len(th.companies))]), device=device)
    pick = model(x)[:, -1, :].float()[:, torch.tensor(th.cities, device=device)].argmax(-1)
    return float((pick.cpu().numpy() == th.hq).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["store", "transformer"], required=True)
    ap.add_argument("--n_q", type=int, required=True, help="people with a training question")
    ap.add_argument("--tokens", type=float, default=100e6)
    ap.add_argument("--size", default="10M")
    ap.add_argument("--cot", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--train_tokens", type=float, default=None, help="default: the biography corpus once")
    ap.add_argument("--max_steps", type=int, default=None, help="cap, for smoke tests only")
    ap.add_argument("--n_probe", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "DONE").exists():
        raise SystemExit(f"{out} is a finished run; refusing to overwrite it")
    out.mkdir(parents=True, exist_ok=True)

    world, corpus, th, split = setup(args.tokens, args.n_q, args.seed)
    probes = probe_sets(corpus, split, args.n_probe)
    base = {"experiment": "e9", "corpus_tokens": corpus.n_docs * world.doc_len, "n_q": args.n_q,
            "seed": args.seed, "probe_counts": {k: int(len(v)) for k, v in probes.items()}}

    if args.arm == "store":
        res = {**base, **run_store(world, corpus, th, split, probes)}
        (out / "result.json").write_text(json.dumps(res, indent=2))
        (out / "DONE").write_text("{}")
        print(json.dumps(res))
        return

    mix = Mixture(th, corpus, split, cot=args.cot, seed=args.seed)
    train_tokens = args.train_tokens or corpus.n_docs * world.doc_len
    steps = max(10, int(train_tokens // (args.batch * (SEQ - 1))))
    if args.max_steps:
        steps = min(steps, args.max_steps)

    def evaluate(model, device):
        m = {"hq_recall": hq_recall(model, th, device)}
        for name, people in probes.items():
            for k, v in twohop_accuracy(model, world, th, people, args.cot, device).items():
                m[f"{k}_{name}"] = v
            m[f"employer_recall_{name}"] = employer_recall(model, world, people, device)
        return m

    mcfg = GPTConfig(vocab_size=th.vocab_size, seq_len=SEQ - 1, **size_preset(args.size))
    tcfg = TrainConfig(batch_size=args.batch, lr=1e-3, max_steps=steps, warmup_steps=min(200, steps // 10),
                       eval_every=max(1, steps // 5), compile=args.compile, seed=args.seed,
                       extra={**base, "arm": "transformer", "size": args.size, "cot": args.cot})
    model = train(mcfg, tcfg, lambda b, d: mix(b, d, SEQ), out, evaluate=evaluate)
    last = [json.loads(line) for line in open(out / "metrics.jsonl") if "hq_recall" in line][-1]
    total_params = sum(p.numel() for p in model.parameters())
    res = {**base, "arm": "transformer", "size": args.size, "cot": args.cot, "steps": steps,
           "non_embedding_params": model.non_embedding_params(), "total_params": total_params,
           "weight_bits_bf16": 16 * total_params,
           **{k: v for k, v in last.items() if k not in ("step", "tokens", "flops", "wall")}}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
