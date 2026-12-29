"""Shared training loop: trains a GPT on a token tensor and logs metrics as JSON lines."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from .model import GPT, GPTConfig


@dataclass
class TrainConfig:
    batch_size: int = 32
    lr: float = 3e-4
    min_lr_frac: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    max_steps: int = 1000
    eval_every: int = 200
    grad_clip: float = 1.0
    dtype: str = "bf16"  # bf16 | fp32
    compile: bool = False
    seed: int = 0
    extra: dict = field(default_factory=dict)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    frac = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * cos)


class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")

    def log(self, **kw) -> None:
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()


def masked_loss(logits: torch.Tensor, targets: torch.Tensor, ignore: int = -100) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore
    )


def train(
    model_cfg: GPTConfig,
    cfg: TrainConfig,
    get_batch: Callable[[int, str], tuple[torch.Tensor, torch.Tensor]],
    out_dir: Path,
    evaluate: Optional[Callable[[GPT, str], dict]] = None,
) -> GPT:
    """get_batch(batch_size, device) -> (inputs, targets); targets use -100 for ignored positions."""
    out_dir = Path(out_dir)
    if (out_dir / "DONE").exists():
        raise FileExistsError(f"{out_dir} is a finished run; refusing to overwrite it")
    if (out_dir / "metrics.jsonl").exists():  # an interrupted run: keep its log, start again
        (out_dir / "metrics.jsonl").rename(out_dir / f"metrics.interrupted-{int(time.time())}.jsonl")
    torch.manual_seed(cfg.seed)
    device = pick_device()
    model = GPT(model_cfg).to(device)
    n_params = model.non_embedding_params()
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.95), fused=(device == "cuda"),
    )
    fwd = torch.compile(model) if cfg.compile else model
    use_bf16 = cfg.dtype == "bf16" and device == "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(
        {"model": asdict(model_cfg), "train": asdict(cfg), "non_embedding_params": n_params,
         "device": device, "torch": torch.__version__}, indent=2))
    log = JsonlLogger(out_dir / "metrics.jsonl")
    tokens_seen = 0
    t0 = time.time()
    for step in range(cfg.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = get_batch(cfg.batch_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = masked_loss(fwd(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        tokens_seen += int((y != -100).sum())
        last = step == cfg.max_steps - 1
        if step % 50 == 0 or last:
            log.log(step=step, train_loss=float(loss.detach()), lr=lr_at(step, cfg), tokens=tokens_seen,
                    flops=6 * n_params * tokens_seen, wall=time.time() - t0)
        if evaluate is not None and (step % cfg.eval_every == 0 or last) and step > 0:
            model.eval()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                metrics = evaluate(model, device)
            model.train()
            log.log(step=step, tokens=tokens_seen, flops=6 * n_params * tokens_seen,
                    wall=time.time() - t0, **metrics)
    if os.environ.get("DC_SAVE_MODEL"):
        torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "DONE").write_text(json.dumps({"steps": cfg.max_steps, "tokens": tokens_seen,
                                              "wall_s": time.time() - t0}))
    return model
