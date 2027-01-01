import json

import numpy as np

from experiments.prep_fineweb import check


def _write(d, train=100, val=10, complete=True, short=False):
    np.zeros(train - (5 if short else 0), np.uint16).tofile(d / "train.bin")
    np.zeros(val, np.uint16).tofile(d / "val.bin")
    meta = {"train_tokens": train, "val_tokens": val}
    if complete:
        meta["complete"] = True
    (d / "meta.json").write_text(json.dumps(meta))


def test_check_accepts_complete_data_and_legacy_meta(tmp_path):
    _write(tmp_path)
    assert check(tmp_path, 100, 10) == []
    _write(tmp_path, complete=False)  # meta.json from before the "complete" flag
    assert check(tmp_path) == []


def test_check_rejects_missing_short_or_wrong_size(tmp_path):
    assert check(tmp_path)  # nothing there
    _write(tmp_path, short=True)
    assert any("train.bin" in p for p in check(tmp_path))
    _write(tmp_path)
    assert check(tmp_path, 200, 10)
