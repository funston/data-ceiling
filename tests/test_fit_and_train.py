import numpy as np

from analysis.fit_scaling import fit
from dc.model import GPTConfig, size_preset
from dc.synthworld import Corpus, World, WorldConfig
from dc.train import TrainConfig, train


def test_fit_recovers_known_law():
    rng = np.random.default_rng(0)
    N = np.exp(rng.uniform(np.log(1e6), np.log(1e9), 60))
    D = np.exp(rng.uniform(np.log(1e8), np.log(1e11), 60))
    L = 1.7 + 400 / N ** 0.34 + 410 / D ** 0.28
    r = fit(N, D, L)
    assert abs(r["E"] - 1.7) < 0.05 and abs(r["alpha"] - 0.34) < 0.05 and abs(r["beta"] - 0.28) < 0.05


def test_tiny_training_reduces_loss(tmp_path):
    w = World(WorldConfig(n_people=200, n_first=20, n_last=20, n_templates=3, filler_vocab=30))
    c = Corpus(w, n_tokens=w.doc_len * 500)
    seq_len = 2 * w.doc_len
    rng = np.random.default_rng(0)
    mcfg = GPTConfig(vocab_size=w.vocab_size, seq_len=seq_len, **size_preset("tiny"))
    tcfg = TrainConfig(batch_size=16, lr=3e-3, max_steps=150, warmup_steps=10, eval_every=1000, dtype="fp32")
    train(mcfg, tcfg, lambda b, d: c.batch(b, seq_len, rng, d), tmp_path)
    import json
    rows = [json.loads(l) for l in open(tmp_path / "metrics.jsonl")]
    assert rows[-1]["train_loss"] < rows[0]["train_loss"] - 1.0


def test_finished_run_is_not_overwritten(tmp_path):
    import pytest
    (tmp_path / "DONE").write_text("{}")
    mcfg = GPTConfig(vocab_size=10, seq_len=8, **size_preset("tiny"))
    with pytest.raises(FileExistsError):
        train(mcfg, TrainConfig(max_steps=1), lambda b, d: None, tmp_path)
