"""E9 world: E1's people plus companies with their own facts, so some questions need two hops.

E1's `World` and `Corpus` are reused unchanged (same seeds, so the biographies and the people's
corpus counts are exactly E1's and E7's). This module adds:

* company documents, one fact each: ``[BOS, company, filler x5, HQ, city, DOT, EOS]``. The company
  tokens are E1's employer values, so a company is named in biographies and described in its own
  documents;
* question documents for a training set of people: ``[BOS, first, last, Q, city, EOS]``, or with
  the bridge written out (chain of thought): ``[BOS, first, last, Q, company, city, EOS]``.

The answer to a question is the headquarters city of the person's employer. No single sentence
states it. Held-out people have biographies in the corpus but never a question document.
"""
from __future__ import annotations

import gzip
import inspect
import math
import sys
from dataclasses import dataclass

import numpy as np
import torch

from .synthworld import ATTRS, BOS, DOT, EOS, PAD, Corpus, World

EMPLOYER = [n for n, _, _ in ATTRS].index("employer")
CITY_ATTR = [n for n, _, _ in ATTRS].index("birth_city")  # headquarters use the same city tokens


class TwoHopWorld:
    def __init__(self, world: World, docs_per_company: int = 20, seed: int = 7):
        self.w = world
        rng = np.random.default_rng(seed)
        self.companies = np.asarray(world.value_ids[EMPLOYER][0])
        self.cities = np.asarray(world.value_ids[CITY_ATTR][0])
        self.hq_marker = world.vocab_size
        self.q_marker = world.vocab_size + 1
        self.vocab_size = world.vocab_size + 2
        self.hq = rng.integers(0, len(self.cities), len(self.companies))  # city index per company
        self.templates = [tuple(int(t) for t in rng.choice(world.filler_ids, world.cfg.filler_len))
                          for _ in range(world.cfg.n_templates)]
        # The fixed set of company documents: each company described docs_per_company times,
        # in rotating templates. The separated system parses exactly this set.
        self.company_pool = [(c, j % len(self.templates)) for c in range(len(self.companies))
                             for j in range(docs_per_company)]

    def employer(self, person: int) -> int:
        """Company index of a person's employer."""
        return int(self.w.values[EMPLOYER][person, 0])

    def answer(self, person: int) -> int:
        """City index of the person's employer's headquarters."""
        return int(self.hq[self.employer(person)])

    def company_doc(self, c: int, template: int) -> np.ndarray:
        return np.asarray([BOS, int(self.companies[c]), *self.templates[template], self.hq_marker,
                           int(self.cities[self.hq[c]]), DOT, EOS], dtype=np.int64)

    def question_doc(self, person: int, cot: bool) -> np.ndarray:
        first, last = (int(t) for t in self.w.names[person])
        bridge = [int(self.companies[self.employer(person)])] if cot else []
        return np.asarray([BOS, first, last, self.q_marker, *bridge,
                           int(self.cities[self.answer(person)]), EOS], dtype=np.int64)


@dataclass
class Split:
    train_people: np.ndarray  # people whose question documents are in training
    heldout: np.ndarray       # people who never get a question document


def split_people(corpus: Corpus, n_q: int, seed: int = 0) -> Split:
    """Half of the people seen in the corpus may get questions; n_q of them do. Everyone else,
    including people never seen, is held out. The split depends only on the seed, not on n_q,
    so larger n_q adds people to the question set without moving anyone out of the held-out set."""
    rng = np.random.default_rng((seed, 9))
    seen = np.where(corpus.counts > 0)[0]
    order = rng.permutation(seen)
    pool = order[: len(order) // 2]
    if n_q > len(pool):
        raise ValueError(f"n_q={n_q} exceeds the {len(pool)} people available for questions")
    train = pool[:n_q]
    heldout = np.setdiff1d(np.arange(corpus.world.cfg.n_people), pool)
    return Split(train, heldout)


class Mixture:
    """Training stream: biographies, company documents and question documents, packed into
    sequences. Company and question documents are drawn with replacement at fixed shares."""

    def __init__(self, th: TwoHopWorld, corpus: Corpus, split: Split, cot: bool,
                 company_share: float = 0.05, question_share: float = 0.05, seed: int = 0):
        self.th, self.c, self.split, self.cot = th, corpus, split, cot
        self.shares = (company_share, question_share)
        self.rng = np.random.default_rng((seed, 17))

    def draw(self) -> np.ndarray:
        u = self.rng.random()
        cs, qs = self.shares
        if u < cs:
            c, j = self.th.company_pool[int(self.rng.integers(len(self.th.company_pool)))]
            return self.th.company_doc(c, j)
        if u < cs + qs and len(self.split.train_people):
            p = int(self.split.train_people[self.rng.integers(len(self.split.train_people))])
            return self.th.question_doc(p, self.cot)
        return self.c.doc(int(self.rng.integers(self.c.n_docs)))

    def __call__(self, b: int, device: str, seq_len: int = 256):
        x = np.full((b, seq_len), PAD, dtype=np.int64)
        for r in range(b):
            row: list[int] = []
            while True:
                d = self.draw()
                if len(row) + len(d) > seq_len:
                    break
                row.extend(int(t) for t in d)
            x[r, : len(row)] = row
        inp = torch.from_numpy(x[:, :-1].copy())
        tgt = torch.from_numpy(x[:, 1:].copy())
        tgt[(tgt == BOS) | (tgt == PAD)] = -100
        return inp.to(device), tgt.to(device)


# ---------------------------------------------------------------------------------------------
# The separated system: a parser, a store, a rule miner. Everything below reads token
# sequences and the token layout only (which ids are names, companies, markers), never the
# world's true values. Its source code is the prior whose size is reported in bits.


class TripleStore:
    """subject tokens -> relation marker -> set of value-token tuples, parsed from sentences."""

    def __init__(self, entity_tokens: set[int], markers: set[int]):
        self.entity_tokens, self.markers = entity_tokens, markers
        self.facts: dict[tuple[int, ...], dict[int, set[tuple[int, ...]]]] = {}

    def add_doc(self, doc: np.ndarray) -> None:
        toks = [int(t) for t in doc if t not in (BOS, EOS)]
        start = 0
        for j, t in enumerate(toks):
            if t != DOT:
                continue
            sent, start = toks[start:j], j + 1
            k = 0
            while k < len(sent) and sent[k] in self.entity_tokens:
                k += 1
            m = next((i for i in range(k, len(sent)) if sent[i] in self.markers), None)
            if k == 0 or m is None:
                continue
            self.facts.setdefault(tuple(sent[:k]), {}).setdefault(sent[m], set()).add(tuple(sent[m + 1:]))

    def get(self, subject: tuple[int, ...], marker: int) -> tuple[int, ...] | None:
        vals = self.facts.get(subject, {}).get(marker)
        return next(iter(vals)) if vals and len(vals) == 1 else None

    def entries(self) -> int:
        return sum(len(v) for rels in self.facts.values() for v in rels.values())


def paths(store: TripleStore, subject: tuple[int, ...], max_len: int = 2):
    """Every relation path of length 1 or 2 from a subject, with the single token it ends at."""
    for m1, vals in store.facts.get(subject, {}).items():
        if len(vals) != 1:
            continue
        (v,) = vals
        if len(v) == 1:
            yield (m1,), v[0]
        if max_len >= 2 and len(v) == 1:
            for m2, vals2 in store.facts.get(v, {}).items():
                if len(vals2) == 1 and len(next(iter(vals2))) == 1:
                    yield (m1, m2), next(iter(vals2))[0]


def follow(store: TripleStore, subject: tuple[int, ...], rule: tuple[int, ...]) -> int | None:
    node: tuple[int, ...] = subject
    for m in rule:
        v = store.get(node, m)
        if v is None:
            return None
        node = v
    return node[0] if len(node) == 1 else None


def mine_rule(store: TripleStore, examples: list[tuple[tuple[int, ...], int]], prior: float = 5.0,
              min_support: int = 2):
    """Best relation path explaining question -> answer, scored as AnyBURL does:
    support / (predictions + prior). Returns (rule, support, predictions, confidence) or None."""
    support: dict[tuple[int, ...], int] = {}
    for s, y in examples:
        for rule, end in paths(store, s):
            if end == y:
                support[rule] = support.get(rule, 0) + 1
    best = None
    for rule, sup in support.items():
        if sup < min_support:
            continue
        preds = sum(follow(store, s, rule) is not None for s, _ in examples)
        conf = sup / (preds + prior)
        if best is None or conf > best[3]:
            best = (rule, sup, preds, conf)
    return best


def prior_bits() -> int:
    """Compressed size of the separated system's code (parser, store, miner), in bits."""
    src = "".join(inspect.getsource(o) for o in (TripleStore, paths, follow, mine_rule))
    return 8 * len(gzip.compress(src.encode(), 9))


def store_bits(store: TripleStore, vocab_size: int) -> int:
    """Bits to write the store down: every token of every entry at log2(vocab) bits."""
    per_token = math.ceil(math.log2(vocab_size))
    total = 0
    for subject, rels in store.facts.items():
        for _m, vals in rels.items():
            for v in vals:
                total += (len(subject) + 1 + len(v)) * per_token
    return total


__all__ = [n for n in dir(sys.modules[__name__]) if not n.startswith("_")]
