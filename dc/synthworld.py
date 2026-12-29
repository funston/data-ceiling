"""E1 synthetic world: biographies of synthetic people with an exactly known entropy.

Each person has six attributes fixed at world creation. A document picks one person from a
Zipf distribution, writes one sentence per attribute in a random order, and fills each
sentence from one of T templates chosen uniformly. Because every choice is explicit, the
entropy per token of the true distribution is computed exactly, and so is the best loss any
model could reach given a particular finite corpus (people never seen in it cannot have
their attributes known; Theorem 3 in the paper).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

# Token layout (all ids are ints in one vocabulary):
PAD, BOS, EOS, DOT = 0, 1, 2, 3
NAME_SLOT, VALUE_SLOT = -1, -2


@dataclass
class WorldConfig:
    n_people: int = 100_000
    zipf_s: float = 1.2
    n_first: int = 400
    n_last: int = 400
    n_templates: int = 50
    filler_vocab: int = 600
    filler_len: int = 5
    seed: int = 0


# (name, number of value tokens, size of each value token's vocabulary)
ATTRS = [
    ("birth_date", 3, (12, 28, 60)),
    ("birth_city", 1, (200,)),
    ("university", 1, (300,)),
    ("major", 1, (100,)),
    ("employer", 1, (300,)),
    ("work_city", 1, (200,)),
]


class World:
    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        nxt = 4
        self.first_ids = np.arange(nxt, nxt + cfg.n_first); nxt += cfg.n_first
        self.last_ids = np.arange(nxt, nxt + cfg.n_last); nxt += cfg.n_last
        self.marker_ids = np.arange(nxt, nxt + len(ATTRS)); nxt += len(ATTRS)
        self.filler_ids = np.arange(nxt, nxt + cfg.filler_vocab); nxt += cfg.filler_vocab
        self.value_ids = []  # per attribute, per value position: array of token ids
        for _, k, sizes in ATTRS:
            per = []
            for s in sizes:
                per.append(np.arange(nxt, nxt + s)); nxt += s
            self.value_ids.append(per)
        self.vocab_size = nxt

        assert cfg.n_people <= cfg.n_first * cfg.n_last
        combos = rng.permutation(cfg.n_first * cfg.n_last)[: cfg.n_people]
        self.names = np.stack([self.first_ids[combos // cfg.n_last], self.last_ids[combos % cfg.n_last]], 1)
        # Attribute values: value index per (person, attribute, value position)
        self.values = [np.stack([rng.integers(0, s, cfg.n_people) for s in sizes], 1) for _, _, sizes in ATTRS]

        ranks = np.arange(1, cfg.n_people + 1, dtype=np.float64)
        p = ranks ** (-cfg.zipf_s)
        self.p_person = p / p.sum()
        self.H_person = float(-(self.p_person * np.log(self.p_person)).sum())

        # Templates: [NAME, NAME, filler x filler_len, marker_a, VALUE x k, DOT]; distinct per attribute.
        self.templates = []
        for a, (_, k, _) in enumerate(ATTRS):
            seen, temps = set(), []
            while len(temps) < cfg.n_templates:
                fill = tuple(rng.choice(self.filler_ids, cfg.filler_len))
                if fill in seen:
                    continue
                seen.add(fill)
                temps.append([NAME_SLOT, NAME_SLOT, *fill, int(self.marker_ids[a]), *([VALUE_SLOT] * k), DOT])
            self.templates.append(temps)
        self.doc_len = 2 + sum(len(t[0]) for t in self.templates)  # BOS ... EOS

    # ----- exact entropies -----
    def doc_entropy(self) -> float:
        """Entropy of one document in nats: person + template choices + sentence order."""
        return self.H_person + len(ATTRS) * math.log(self.cfg.n_templates) + math.lgamma(len(ATTRS) + 1)

    def n_predicted(self) -> int:
        return self.doc_len - 1  # every token after BOS is predicted

    def true_entropy_per_token(self) -> float:
        return self.doc_entropy() / self.n_predicted()

    def value_entropy(self) -> float:
        """Nats needed to state all attribute values of a person nobody has seen."""
        return float(sum(math.log(s) for _, _, sizes in ATTRS for s in sizes))

    def corpus_floor_per_token(self, counts: np.ndarray) -> float:
        """Lowest loss reachable by any model trained on a corpus with these per-person counts.

        A person absent from the corpus has values that are, to the learner, uniform over each
        value vocabulary. Lower bound: ignores the extra cost of not knowing the exact name
        distribution, so the true corpus floor is at least this.
        """
        unseen_mass = float(self.p_person[counts == 0].sum())
        return (self.doc_entropy() + unseen_mass * self.value_entropy()) / self.n_predicted()

    # ----- sampling -----
    def sample_people(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.cfg.n_people, size=n, p=self.p_person)

    def render(self, person: int, rng: np.random.Generator) -> np.ndarray:
        order = rng.permutation(len(ATTRS))
        out = [BOS]
        for a in order:
            t = self.templates[a][rng.integers(self.cfg.n_templates)]
            vals = [int(self.value_ids[a][j][self.values[a][person, j]]) for j in range(len(self.value_ids[a]))]
            name = list(self.names[person])
            ni = vi = 0
            for tok in t:
                if tok == NAME_SLOT:
                    out.append(int(name[ni])); ni += 1
                elif tok == VALUE_SLOT:
                    out.append(vals[vi]); vi += 1
                else:
                    out.append(int(tok))
        out.append(EOS)
        return np.asarray(out, dtype=np.int64)

    def probe(self, person: int, a: int, template: int = 0) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
        """Prompt up to the value slot, plus candidate token ids and the true value indices."""
        t = self.templates[a][template]
        name = list(self.names[person])
        prompt, ni = [BOS], 0
        for tok in t:
            if tok == VALUE_SLOT:
                break
            if tok == NAME_SLOT:
                prompt.append(int(name[ni])); ni += 1
            else:
                prompt.append(int(tok))
        truth = [int(v) for v in self.values[a][person]]
        return np.asarray(prompt), self.value_ids[a], truth


class Corpus:
    """A fixed finite corpus: n_docs documents, each regenerated deterministically from its index."""

    def __init__(self, world: World, n_tokens: int, seed: int = 1):
        self.world = world
        self.n_docs = max(1, n_tokens // world.doc_len)
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.people = world.sample_people(self.n_docs, rng)
        self.counts = np.bincount(self.people, minlength=world.cfg.n_people)

    def doc(self, i: int) -> np.ndarray:
        return self.world.render(int(self.people[i]), np.random.default_rng((self.seed, i)))

    def once_seen_fraction(self) -> float:
        """Good-Turing estimate of missing mass: share of documents whose person appears once."""
        return float((self.counts == 1).sum() / self.n_docs)

    def batch(self, batch_size: int, seq_len: int, rng: np.random.Generator, device: str,
              fresh: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Document-aligned sequences. Targets are -100 where the next token is a BOS."""
        per_seq = seq_len // self.world.doc_len
        assert per_seq >= 1, "seq_len must hold at least one document"
        L = per_seq * self.world.doc_len
        x = np.full((batch_size, L), PAD, dtype=np.int64)
        for r in range(batch_size):
            docs = []
            for _ in range(per_seq):
                if fresh:
                    docs.append(self.world.render(int(self.world.sample_people(1, rng)[0]), rng))
                else:
                    docs.append(self.doc(int(rng.integers(self.n_docs))))
            x[r] = np.concatenate(docs)
        inp = torch.from_numpy(x[:, :-1].copy())
        tgt = torch.from_numpy(x[:, 1:].copy())
        tgt[tgt == BOS] = -100
        return inp.to(device), tgt.to(device)
