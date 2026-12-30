import numpy as np

from dc import factstore
from dc.synthworld import ATTRS, Corpus, World, WorldConfig


def small():
    w = World(WorldConfig(n_people=300, n_first=30, n_last=30, n_templates=4, filler_vocab=40))
    return w, Corpus(w, n_tokens=w.doc_len * 400)


def test_store_recalls_seen_and_abstains_on_unseen():
    w, c = small()
    fs = factstore.build(w, c)
    for p in range(w.cfg.n_people):
        for a in range(len(ATTRS)):
            prompt, _, _ = w.probe(p, a)
            v = fs.lookup(int(prompt[1]), int(prompt[2]), a)
            truth = tuple(int(w.value_ids[a][j][w.values[a][p, j]]) for j in range(len(w.value_ids[a])))
            if c.counts[p] == 0:
                assert v is None
            else:
                assert v == truth


def test_name_index_matches_corpus_people():
    w, c = small()
    fs = factstore.build(w, c)
    for name, docs in fs.docs_by_name.items():
        people = {int(c.people[i]) for i in docs}
        assert len(people) == 1  # names are unique in this world


def test_retrieval_batch_masks_context():
    from experiments.e7_memory import RetrievalBatcher
    w, c = small()
    b = RetrievalBatcher(w, c, factstore.build(w, c), k=2, seed=0)
    x, y = b(4, "cpu")
    ctx = 2 * w.doc_len
    assert (y[:, : ctx - 1] == -100).all()
    assert int((y != -100).sum()) == 4 * (w.doc_len - 1)
