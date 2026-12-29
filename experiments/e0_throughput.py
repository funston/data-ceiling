"""E0: measure training throughput on this machine, to size every later run.

Writes results/e0/throughput.jsonl with tokens/s and achieved TFLOP/s (6 * N * tokens / s)
for each model size and precision. Usage:
    python -m experiments.e0_throughput --sizes 10M 50M 150M --out results/e0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dc.model import GPT, GPTConfig, size_preset
from dc.train import masked_loss, pick_device


def bench(size: str, dtype: str, compile_: bool, seq_len: int, batch: int, steps: int, device: str) -> dict:
    cfg = GPTConfig(vocab_size=32_000, seq_len=seq_len, **size_preset(size))
    model = GPT(cfg).to(device)
    n = model.non_embedding_params()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=(device == "cuda"))
    fwd = torch.compile(model) if compile_ else model
    use_bf16 = dtype == "bf16" and device == "cuda"
    x = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=device)

    def step():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = masked_loss(fwd(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(3):  # warm-up, includes compilation
        step()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    toks = batch * seq_len * steps
    return {
        "size": size, "non_embedding_params": n, "dtype": dtype, "compile": compile_,
        "seq_len": seq_len, "batch": batch, "tokens_per_s": toks / dt,
        "achieved_tflops": 6 * n * toks / dt / 1e12,
        "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else None,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["10M", "50M", "150M"])
    ap.add_argument("--dtypes", nargs="+", default=["bf16"])
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--out", default="results/e0")
    args = ap.parse_args()
    device = pick_device()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "throughput.jsonl", "a") as f:
        for size in args.sizes:
            for dtype in args.dtypes:
                for comp in ([False] if args.no_compile else [False, True]):
                    r = bench(size, dtype, comp, args.seq_len, args.batch, args.steps, device)
                    print(json.dumps(r)); f.write(json.dumps(r) + "\n"); f.flush()


if __name__ == "__main__":
    main()
