"""Download and tokenize a fixed slice of FineWeb-Edu for E2.

Writes data/fineweb_edu/{train,val}.bin as uint16 GPT-2 token ids (EOT between documents) and
meta.json with the dataset revision and token counts. Needs `pip install datasets tiktoken`.
    python -m experiments.prep_fineweb --train_tokens 1e9 --val_tokens 10e6
    python -m experiments.prep_fineweb --check      # exit 0 if the prepared data is complete

Each .bin is written to a .tmp file and renamed only when full, and meta.json (with
"complete": true) is written last, so a crash never leaves a file that looks finished. If the data
is already complete, the script does nothing. It ends with os._exit so the streaming download's
background threads cannot crash the interpreter at shutdown (seen on the Spark: PyGILState_Release
fatal error, exit 134, after all data had been written).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def check(out: Path, train_tokens: int | None = None, val_tokens: int | None = None) -> list[str]:
    """Return a list of problems with the prepared data (empty if complete)."""
    meta_p = out / "meta.json"
    if not meta_p.exists():
        return [f"{meta_p} missing"]
    meta = json.loads(meta_p.read_text())
    problems = []
    if not meta.get("complete", "train_tokens" in meta):  # older meta.json had no flag
        problems.append("meta.json not marked complete")
    for split, want in (("train", train_tokens), ("val", val_tokens)):
        n = meta.get(f"{split}_tokens")
        if n is None:
            problems.append(f"meta.json has no {split}_tokens"); continue
        if want is not None and n != want:
            problems.append(f"{split}: prepared {n} tokens, asked for {want}")
        p = out / f"{split}.bin"
        size = p.stat().st_size if p.exists() else -1
        if size != 2 * n:
            problems.append(f"{p}: {size} bytes, expected {2 * n}")
    return problems


def prepare(args) -> None:
    import tiktoken
    from datasets import load_dataset

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=args.name, split="train", streaming=True)
    # Validation documents come first in stream order, so train and val never share a document.
    targets = [("val", int(args.val_tokens)), ("train", int(args.train_tokens))]
    it = iter(ds)
    meta = {"dataset": "HuggingFaceFW/fineweb-edu", "name": args.name, "tokenizer": "gpt2"}
    (out / "meta.json").unlink(missing_ok=True)
    for split, n in targets:
        buf = np.empty(n, dtype=np.uint16); k = 0; docs = 0
        while k < n:
            ids = enc.encode_ordinary(next(it)["text"]) + [enc.eot_token]
            take = min(len(ids), n - k)
            buf[k:k + take] = ids[:take]; k += take; docs += 1
        tmp = out / f"{split}.bin.tmp"
        with open(tmp, "wb") as f:
            buf.tofile(f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, out / f"{split}.bin")
        meta[f"{split}_tokens"] = n; meta[f"{split}_docs"] = docs
        print(split, n, docs, flush=True)
    meta["complete"] = True
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2)); os.replace(tmp, out / "meta.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_tokens", type=float, default=1e9)
    ap.add_argument("--val_tokens", type=float, default=10e6)
    ap.add_argument("--name", default="sample-10BT")
    ap.add_argument("--out", default="data/fineweb_edu")
    ap.add_argument("--check", action="store_true", help="only check the prepared data")
    args = ap.parse_args()
    out = Path(args.out)
    want = (int(args.train_tokens), int(args.val_tokens))
    if args.check:
        problems = check(out)
        print("\n".join(problems) if problems else f"complete: {json.loads((out / 'meta.json').read_text())}")
        return 1 if problems else 0
    if not check(out, *want):
        print(f"{out} already complete; nothing to do")
        return 0
    prepare(args)
    problems = check(out, *want)
    print("\n".join(problems) if problems else "done: data complete", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)  # skip interpreter shutdown; see module docstring
