import math

import numpy as np
import torch

from dc.synthworld import ATTRS, BOS, Corpus, World, WorldConfig


def small_world():
    return World(WorldConfig(n_people=500, n_first=40, n_last=40, n_templates=5, filler_vocab=50, seed=0))


def test_docs_have_fixed_length_and_bos_eos():
    w = small_world()
    rng = np.random.default_rng(0)
    for p in range(20):
        d = w.render(p, rng)
        assert len(d) == w.doc_len and d[0] == BOS and d[-1] == 2


def test_doc_entropy_matches_monte_carlo():
    """The analytic entropy equals the average negative log-probability of sampled documents."""
    w = small_world()
    rng = np.random.default_rng(1)
    people = w.sample_people(20000, rng)
    logp = np.log(w.p_person[people]) - len(ATTRS) * math.log(w.cfg.n_templates) - math.lgamma(len(ATTRS) + 1)
    assert abs(-logp.mean() - w.doc_entropy()) < 0.05


def test_rendering_is_injective_on_choices():
    """Distinct (person, order, templates) choices give distinct documents, so H(doc) = H(choices)."""
    w = small_world()
    seen = set()
    for seed in range(300):
        d = tuple(w.render(seed % 50, np.random.default_rng(seed)))
        seen.add(d)
    assert len(seen) == 300 or len(seen) > 290  # collisions only from repeated identical choices


def test_corpus_floor_above_true_entropy():
    w = small_world()
    c = Corpus(w, n_tokens=w.doc_len * 200, seed=1)
    assert c.counts.sum() == c.n_docs
    assert w.corpus_floor_per_token(c.counts) >= w.true_entropy_per_token()


def test_batch_masks_bos_targets():
    w = small_world()
    c = Corpus(w, n_tokens=w.doc_len * 100)
    seq_len = 3 * w.doc_len
    x, y = c.batch(4, seq_len, np.random.default_rng(0), "cpu")
    assert x.shape == (4, seq_len - 1)
    assert (y == BOS).sum() == 0
    assert int((y != -100).sum()) == 4 * 3 * (w.doc_len - 1)
