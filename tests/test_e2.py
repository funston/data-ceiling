import numpy as np

from experiments.e2_repeat import EpochSampler


def test_epoch_sampler_covers_every_window_once_per_epoch():
    data = np.arange(101, dtype=np.uint16)
    s = EpochSampler(data, seq_len=10, seed=0)
    starts = []
    for _ in range(5):
        x, y = s(2, "cpu")
        starts += [int(r[0]) for r in x]
        assert (y[:, :-1] == x[:, 1:]).all()
    assert sorted(starts) == list(range(0, 100, 10)) and s.epoch == 0
    s(1, "cpu")
    assert s.epoch == 1
