"""E7 memory: a symbolic fact store and a name index, both built only from corpus text.

Nothing here reads the world's true values or the corpus's person ids: the parser sees token
sequences and the World's token layout (which ids are names, markers and values), which is
the hand-built prior whose size E7 reports in bits.
"""
from __future__ import annotations

import numpy as np

from .synthworld import ATTRS, BOS, DOT, EOS, World


class FactStore:
    """(first, last, attribute) -> value tokens, parsed from documents. Conflicts are kept, so
    a lookup can abstain when the text disagrees with itself."""

    def __init__(self, world: World):
        self.w = world
        self.marker_to_attr = {int(m): a for a, m in enumerate(world.marker_ids)}
        self.names = set(int(t) for t in world.first_ids) | set(int(t) for t in world.last_ids)
        self.facts: dict[tuple[int, int, int], set[tuple[int, ...]]] = {}
        self.docs_by_name: dict[tuple[int, int], list[int]] = {}

    def add_doc(self, i: int, doc: np.ndarray) -> None:
        toks = [int(t) for t in doc if t not in (BOS, EOS)]
        start = 0
        for j, t in enumerate(toks):
            if t != DOT:
                continue
            sent, start = toks[start:j], j + 1
            name = (sent[0], sent[1])
            m = next(k for k, s in enumerate(sent) if s in self.marker_to_attr)
            a = self.marker_to_attr[sent[m]]
            value = tuple(sent[m + 1:])
            self.facts.setdefault((*name, a), set()).add(value)
            if not self.docs_by_name.get(name) or self.docs_by_name[name][-1] != i:
                self.docs_by_name.setdefault(name, []).append(i)

    def lookup(self, first: int, last: int, a: int):
        """The value tokens, or None (abstain) if the name/attribute is absent or contradictory."""
        vals = self.facts.get((first, last, a))
        return next(iter(vals)) if vals and len(vals) == 1 else None


def build(world: World, corpus) -> FactStore:
    fs = FactStore(world)
    for i in range(corpus.n_docs):
        fs.add_doc(i, corpus.doc(i))
    return fs


def parser_bits() -> int:
    """Compressed size of the code that defines the parser (the prior), in bits."""
    import gzip
    import inspect
    import sys
    return 8 * len(gzip.compress(inspect.getsource(sys.modules[__name__]).encode(), 9))
