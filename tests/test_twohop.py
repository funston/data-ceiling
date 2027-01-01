import numpy as np
import torch

from dc.model import GPT, GPTConfig
from dc.synthworld import BOS, PAD, Corpus, World, WorldConfig
from dc.twohop import (EMPLOYER, Mixture, TripleStore, TwoHopWorld, follow, mine_rule, prior_bits,
                       split_people, store_bits)
from experiments.e9_twohop import probe_sets, run_store, twohop_accuracy


def small():
    w = World(WorldConfig(n_people=400, n_first=40, n_last=40, n_templates=5, filler_vocab=50, seed=0))
    c = Corpus(w, n_tokens=w.doc_len * 3000, seed=1)
    return w, c, TwoHopWorld(w, docs_per_company=3)


def test_company_and_question_docs_state_the_right_facts():
    w, _, th = small()
    d = th.company_doc(5, 0)
    assert d[0] == BOS and d[1] == th.companies[5] and d[-3] == th.cities[th.hq[5]]
    p = 7
    q = th.question_doc(p, cot=True)
    assert q[3] == th.q_marker and q[4] == th.companies[th.employer(p)]
    assert q[5] == th.cities[th.answer(p)] == th.cities[th.hq[w.values[EMPLOYER][p, 0]]]


def test_split_is_stable_as_n_q_grows():
    _, c, _ = small()
    a, b = split_people(c, 5), split_people(c, 50)
    assert set(a.train_people) <= set(b.train_people)
    assert np.array_equal(a.heldout, b.heldout)
    assert not set(b.heldout) & set(b.train_people)
    assert all(c.counts[p] > 0 for p in b.train_people)


def test_mixture_packs_and_masks():
    _, c, th = small()
    mix = Mixture(th, c, split_people(c, 20), cot=False, company_share=0.3, question_share=0.3)
    x, y = mix(4, "cpu", seq_len=128)
    assert x.shape == (4, 127)
    assert not ((y == BOS) | (y == PAD)).any()
    assert (x == th.q_marker).any() and (x == th.hq_marker).any()


def _store(w, c, th):
    ents = {int(t) for t in w.first_ids} | {int(t) for t in w.last_ids} | {int(t) for t in th.companies}
    s = TripleStore(ents, {int(m) for m in w.marker_ids} | {th.hq_marker})
    for i in range(c.n_docs):
        s.add_doc(c.doc(i))
    for cj in th.company_pool:
        s.add_doc(th.company_doc(*cj))
    return s


def test_store_mines_employer_then_hq_from_few_examples():
    w, c, th = small()
    store = _store(w, c, th)
    split = split_people(c, 5)
    ex = []
    for p in split.train_people:
        d = [int(t) for t in th.question_doc(int(p), cot=False)]
        ex.append((tuple(d[1:3]), d[-2]))
    rule, sup, preds, conf = mine_rule(store, ex)
    assert list(rule) == [int(w.marker_ids[EMPLOYER]), th.hq_marker] and sup == 5
    p = int(split.heldout[c.counts[split.heldout] > 0][0])
    assert follow(store, tuple(int(t) for t in w.names[p]), rule) == th.cities[th.answer(p)]
    assert prior_bits() > 0 and store_bits(store, th.vocab_size) > 0


def test_store_arm_is_exact_on_seen_and_abstains_on_unseen():
    w, c, th = small()
    split = split_people(c, 10)
    res = run_store(w, c, th, split, probe_sets(c, split, 50))
    assert res["rule_is_employer_then_hq"]
    assert res["acc_heldout_0"] == 0 and res["answered_heldout_0"] == 0
    assert res["acc_heldout_1"] == 1.0


def test_twohop_accuracy_runs_with_and_without_cot():
    w, c, th = small()
    m = GPT(GPTConfig(vocab_size=th.vocab_size, seq_len=64, n_layer=1, n_head=1, d_model=16))
    people = np.arange(10)
    plain = twohop_accuracy(m, w, th, people, cot=False, device="cpu")
    cot = twohop_accuracy(m, w, th, people, cot=True, device="cpu")
    assert 0 <= plain["acc"] <= 1 and "bridge_acc" in cot
    assert torch.is_tensor(torch.tensor(th.hq))
