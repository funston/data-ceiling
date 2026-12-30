import numpy as np

from dc import grammar as G


def test_structured_learner_recovers_grammar_with_enough_data():
    g = G.Grammar(G.PRESETS["K1"])
    train = g.dataset(400, seed=1)
    test = g.dataset(300, seed=2)
    sl = G.StructuredLearner(g).fit(train)
    assert sl.lexicon == g.lexicon
    assert sl.accuracy(test) > 0.95


def test_structured_learner_fails_with_too_little_data():
    g = G.Grammar(G.PRESETS["K3"])
    sl = G.StructuredLearner(g).fit(g.dataset(20, seed=1))
    assert sl.accuracy(g.dataset(300, seed=2)) < 0.5


def test_outputs_fit_sequence_length():
    from experiments.e3a_grammar import SEQ
    for k in G.PRESETS:
        g = G.Grammar(G.PRESETS[k])
        for x, y in g.dataset(2000, seed=0):
            assert len(x) + 1 + len(y) + 1 <= SEQ


def test_dataset_excludes_held_out_inputs():
    g = G.Grammar(G.PRESETS["K2"])
    held = {x for x, _ in g.dataset(500, seed=9)}
    assert not held & {x for x, _ in g.dataset(500, seed=3, exclude=held)}


def test_active_learner_needs_fewer_examples_than_passive():
    g = G.Grammar(G.PRESETS["K2"])
    test = g.dataset(500, seed=2)
    active = G.ActiveStructuredLearner(g, seed=0).fit_active(budget=80)
    passive = G.StructuredLearner(g, seed=0).fit(g.dataset(80, seed=1))
    assert len(active.queries) <= 80
    assert active.accuracy(test) > passive.accuracy(test)
