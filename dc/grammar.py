"""Procedural compositional grammar for E3a, with a tunable description length K.

A grammar instance has n_prims primitive words, each meaning one output symbol, plus unary and
binary operator words, each meaning one function from a fixed candidate set. An input is
    term | term BIN term,   term = PRIM UN*  (0 to max_unary unary operators)
and its output is the evaluated symbol sequence. K, the number of bits needed to write the
grammar down given the candidate sets, is grammar.description_bits().
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Candidate meanings for operator words. The structured learner knows these lists (its prior).
UNARY = {
    "twice": lambda x: x + x,
    "thrice": lambda x: x + x + x,
    "reverse": lambda x: x[::-1],
    "mirror": lambda x: x + x[::-1],
    "drop_last": lambda x: x[:-1] if len(x) > 1 else x,
    "rotate": lambda x: x[1:] + x[:1],
}
BINARY = {
    "concat": lambda a, b: a + b,
    "concat_rev": lambda a, b: b + a,
    "interleave": lambda a, b: [t for pair in zip(a, b) for t in pair] + a[len(b):] + b[len(a):],
    "sandwich": lambda a, b: a + b + a,
}
UNARY_NAMES, BINARY_NAMES = list(UNARY), list(BINARY)

PAD, SEP, EOS = 0, 1, 2


@dataclass
class GrammarConfig:
    n_prims: int = 20
    n_unary: int = 3
    n_binary: int = 2
    max_unary: int = 2
    p_binary: float = 0.5
    seed: int = 0


PRESETS = {  # K grows roughly 10x from one to the next
    "K1": GrammarConfig(n_prims=8, n_unary=2, n_binary=1),
    "K2": GrammarConfig(n_prims=40, n_unary=4, n_binary=2),
    "K3": GrammarConfig(n_prims=300, n_unary=6, n_binary=4),
}


class Grammar:
    def __init__(self, cfg: GrammarConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        # Input vocabulary: [PAD, SEP, EOS, prims..., unary words..., binary words...]
        self.prim_ids = list(range(3, 3 + cfg.n_prims))
        self.un_ids = list(range(self.prim_ids[-1] + 1, self.prim_ids[-1] + 1 + cfg.n_unary))
        self.bin_ids = list(range(self.un_ids[-1] + 1, self.un_ids[-1] + 1 + cfg.n_binary))
        self.out_offset = self.bin_ids[-1] + 1
        self.vocab_size = self.out_offset + cfg.n_prims
        # Meanings: prim -> output symbol (a permutation), op word -> candidate function name.
        perm = rng.permutation(cfg.n_prims)
        self.lexicon = {w: int(self.out_offset + perm[i]) for i, w in enumerate(self.prim_ids)}
        self.un_meaning = {w: UNARY_NAMES[i] for w, i in zip(self.un_ids, rng.choice(len(UNARY), cfg.n_unary, replace=cfg.n_unary > len(UNARY)))}
        self.bin_meaning = {w: BINARY_NAMES[i] for w, i in zip(self.bin_ids, rng.choice(len(BINARY), cfg.n_binary, replace=cfg.n_binary > len(BINARY)))}

    def description_bits(self) -> float:
        c = self.cfg
        return c.n_prims * math.log2(c.n_prims) + c.n_unary * math.log2(len(UNARY)) + c.n_binary * math.log2(len(BINARY))

    def sample_input(self, rng: np.random.Generator) -> list[int]:
        def term():
            t = [int(rng.choice(self.prim_ids))]
            t += [int(rng.choice(self.un_ids)) for _ in range(rng.integers(0, self.cfg.max_unary + 1))]
            return t
        if rng.random() < self.cfg.p_binary:
            return term() + [int(rng.choice(self.bin_ids))] + term()
        return term()

    def evaluate(self, x: list[int], lexicon=None, un=None, bi=None) -> list[int]:
        """Evaluate an input under the true meanings, or under hypothesised ones if given."""
        lexicon, un, bi = lexicon or self.lexicon, un or self.un_meaning, bi or self.bin_meaning

        def term(ts):
            out = [lexicon.get(ts[0], -1)]
            for w in ts[1:]:
                out = UNARY[un[w]](out)
            return out
        for i, w in enumerate(x):
            if w in self.bin_ids:
                return BINARY[bi[w]](term(x[:i]), term(x[i + 1:]))
        return term(x)

    def dataset(self, n: int, seed: int, exclude: set | None = None) -> list[tuple[tuple, tuple]]:
        rng = np.random.default_rng(seed)
        out, guard = [], 0
        while len(out) < n and guard < 50 * n + 1000:
            guard += 1
            x = tuple(self.sample_input(rng))
            if exclude is not None and x in exclude:
                continue
            out.append((x, tuple(self.evaluate(list(x)))))
        return out

    def max_len(self) -> int:
        t = 1 + self.cfg.max_unary
        return 2 * t + 1 + 1 + 3 * (2 * 3 ** self.cfg.max_unary) + 1  # input, SEP, output bound, EOS


class StructuredLearner:
    """Knows the grammar's form and the candidate operator meanings; infers which is which.

    Its prior is the syntax (which words are primitives, unary or binary) and the candidate
    lists UNARY and BINARY. It learns the lexicon from co-occurrence and then picks each
    operator's meaning by coordinate ascent on exact-match training accuracy.
    """

    def __init__(self, g: Grammar, seed: int = 0):
        self.g, self.rng = g, np.random.default_rng(seed)

    def fit(self, data, rounds: int = 5) -> "StructuredLearner":
        g = self.g
        co = {w: {} for w in g.prim_ids}
        seen = {w: 0 for w in g.prim_ids}
        for x, y in data:
            ys = set(y)
            for w in set(x):
                if w in co:
                    seen[w] += 1
                    for s in ys:
                        co[w][s] = co[w].get(s, 0) + 1
        self.lexicon = {}
        for w in g.prim_ids:
            if co[w]:
                best = max(co[w].values())
                ties = sorted(s for s, c in co[w].items() if c == best)
                self.lexicon[w] = int(self.rng.choice(ties))
        self.un = {w: UNARY_NAMES[0] for w in g.un_ids}
        self.bi = {w: BINARY_NAMES[0] for w in g.bin_ids}
        for _ in range(rounds):
            for w in g.un_ids:
                self.un[w] = self._best(data, w, UNARY_NAMES, "un")
            for w in g.bin_ids:
                self.bi[w] = self._best(data, w, BINARY_NAMES, "bi")
        return self

    def _best(self, data, w, names, kind):
        ops = set(self.g.un_ids) | set(self.g.bin_ids)
        rel = [(x, y) for x, y in data if w in x]
        alone = [(x, y) for x, y in rel if not (set(x) & ops) - {w}]
        every = rel
        rel = alone or rel  # rank by examples where w is the only operator word, break ties on all
        if not rel:
            return getattr(self, kind)[w]
        scores = []
        for name in names:
            h = dict(getattr(self, kind)); h[w] = name
            un, bi = (h, self.bi) if kind == "un" else (self.un, h)
            scores.append((sum(self._eval(x, un, bi) == list(y) for x, y in rel),
                           sum(self._eval(x, un, bi) == list(y) for x, y in every)))
        return names[max(range(len(names)), key=lambda k: scores[k])]

    def _eval(self, x, un, bi):
        return self.g.evaluate(list(x), self.lexicon, un, bi)

    def predict(self, x) -> list[int]:
        return self._eval(x, self.un, self.bi)

    def accuracy(self, data) -> float:
        return float(np.mean([self.predict(x) == list(y) for x, y in data]))


class ActiveStructuredLearner(StructuredLearner):
    """Same prior as StructuredLearner, but it chooses its own inputs and asks for their outputs.

    E6 compares it with the passive learner at equal numbers of examples. Strategy: ask two
    primitives alone; identify a binary operator from inputs built of known primitives; then
    learn the remaining primitives two per question through that operator; then pin down each
    operator word by asking the pool input whose outputs differ most across its remaining
    meanings, discarding meanings that disagree with the answer (version-space halving).
    """

    def fit_active(self, budget: int, pool_draws: int = 3000) -> "ActiveStructuredLearner":
        g, rng = self.g, self.rng
        self.queries, self.lexicon = [], {}
        self.cand = {**{w: list(UNARY_NAMES) for w in g.un_ids}, **{w: list(BINARY_NAMES) for w in g.bin_ids}}
        unknown = [int(w) for w in rng.permutation(g.prim_ids)]

        def room():
            return len(self.queries) < budget

        def ask(x):
            y = g.evaluate(list(x))
            self.queries.append((tuple(x), tuple(y)))
            return y

        for _ in range(2):
            if room() and unknown:
                w = unknown.pop()
                self.lexicon[w] = ask([w])[0]
        for w in g.bin_ids:
            self._resolve(w, ask, room, pool_draws)
            if len(self.cand[w]) and self._pairs_readable(w):
                break
        reader = next((w for w in g.bin_ids if self._pairs_readable(w)), None)
        while room() and unknown:
            if reader is not None and len(unknown) >= 2:
                a, b = unknown.pop(), unknown.pop()
                y = ask([a, reader, b])
                order = self._singleton_order(reader)
                self.lexicon[a], self.lexicon[b] = y[order.index("a")], y[order.index("b")]
            else:
                w = unknown.pop()
                self.lexicon[w] = ask([w])[0]
        progress = True
        while progress and room():
            progress = False
            for w in sorted(self.cand, key=lambda v: -len(self.cand[v])):
                if len(self.cand[w]) > 1 and room():
                    progress |= self._resolve(w, ask, room, pool_draws)
        self.un = {w: self.cand[w][0] for w in g.un_ids}
        self.bi = {w: self.cand[w][0] for w in g.bin_ids}
        return self

    def _meanings(self, assign: dict):
        """Operator meanings with `assign` overriding the first remaining candidate of each word."""
        un = {k: assign.get(k, self.cand[k][0]) for k in self.g.un_ids}
        bi = {k: assign.get(k, self.cand[k][0]) for k in self.g.bin_ids}
        return un, bi

    def _singleton_order(self, w):
        return BINARY[self.cand[w][0]](["a"], ["b"])

    def _pairs_readable(self, w):
        """True if every remaining meaning of w places two single symbols the same way."""
        return len({tuple(BINARY[n](["a"], ["b"])) for n in self.cand[w]}) == 1

    def _resolve(self, w, ask, room, pool_draws, max_open: int = 2) -> bool:
        """Ask one question that best splits the remaining meanings of w (and of at most one other
        unresolved word in the same input), then keep only meanings consistent with the answer.
        Returns True if it asked."""
        import itertools
        g = self.g
        if len(self.cand[w]) < 2 or not room():
            return False
        best, best_key = None, (1, 0)
        known = list(self.lexicon)
        for _ in range(pool_draws):
            # Sample an input's shape from the grammar, then fill it with primitives already known.
            x = [int(self.rng.choice(known)) if t in g.prim_ids else t for t in g.sample_input(self.rng)]
            if w not in x:
                continue
            open_ops = sorted({t for t in x if t in self.cand and len(self.cand[t]) > 1})
            if len(open_ops) > max_open:
                continue
            combos = list(itertools.product(*[self.cand[t] for t in open_ops]))
            outs = {tuple(g.evaluate(x, self.lexicon, *self._meanings(dict(zip(open_ops, c))))) for c in combos}
            key = (len(outs), -len(open_ops))  # most distinct answers, then fewest unknown words
            if key > best_key:
                best, best_key, best_ops, best_combos = x, key, open_ops, combos
        if best is None:
            return False
        y = ask(best)
        ok = [c for c in best_combos if g.evaluate(best, self.lexicon, *self._meanings(dict(zip(best_ops, c)))) == y]
        for k, t in enumerate(best_ops):
            keep = [n for n in self.cand[t] if any(c[k] == n for c in ok)]
            self.cand[t] = keep or self.cand[t]
        return True
