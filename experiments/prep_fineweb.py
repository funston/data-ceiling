"""Download and tokenize a fixed slice of FineWeb-Edu for E2.

Writes data/fineweb_edu/{train,val}.bin as uint16 GPT-2 token ids (EOT between documents) and
meta.json with the dataset revision and token counts. Needs `pip install datasets tiktoken`.
    python -m experiments.prep_fineweb --train_tokens 1e9 --val_tokens 10e6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_tokens", type=float, default=1e9)
    ap.add_argument("--val_tokens", type=float, default=10e6)
    ap.add_argument("--name", default="sample-10BT")
    ap.add_argument("--out", default="data/fineweb_edu")
    args = ap.parse_args()
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=args.name, split="train", streaming=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    # Validation documents come first in stream order, so train and val never share a document.
    targets = [("val", int(args.val_tokens)), ("train", int(args.train_tokens))]
    it = iter(ds)
    meta = {"dataset": "HuggingFaceFW/fineweb-edu", "name": args.name, "tokenizer": "gpt2"}
    for split, n in targets:
        buf = np.empty(n, dtype=np.uint16); k = 0; docs = 0
        while k < n:
            ids = enc.encode_ordinary(next(it)["text"]) + [enc.eot_token]
            take = min(len(ids), n - k)
            buf[k:k + take] = ids[:take]; k += take; docs += 1
        buf.tofile(out / f"{split}.bin")
        meta[f"{split}_tokens"] = n; meta[f"{split}_docs"] = docs
        print(split, n, docs)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
