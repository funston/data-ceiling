"""Summarise E1: final losses against the exact entropy, the free scaling fit, and recall by bucket.

Reads results/e1/*/ and writes results/e1/summary.json.
    python -m analysis.e1_summary
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.fit_scaling import bootstrap


def main(root: str = "results/e1") -> dict:
    runs = []
    for d in sorted(Path(root).glob("*/")):
        if not (d / "DONE").exists():
            continue
        w = json.loads((d / "world.json").read_text()); c = json.loads((d / "config.json").read_text())
        ev = [json.loads(l) for l in open(d / "metrics.jsonl") if "loss_fresh" in l][-1]
        runs.append({"run": d.name, "N": c["non_embedding_params"], "size": c["train"]["extra"]["size"],
                     "D": ev["tokens"], "corpus_tokens": w["corpus_tokens"], "loss_fresh": ev["loss_fresh"],
                     "loss_train_docs": ev["loss_train_docs"], "true_entropy": w["true_entropy_per_token"],
                     "corpus_floor": w["corpus_floor_per_token"], "gap_to_entropy": ev["loss_fresh"] - w["true_entropy_per_token"],
                     "once_seen_fraction": w["once_seen_fraction"],
                     "recall": {k[7:]: v for k, v in ev.items() if k.startswith("recall_")}})
    N = np.array([r["N"] for r in runs], float); D = np.array([r["D"] for r in runs], float)
    L = np.array([r["loss_fresh"] for r in runs], float)
    fit = bootstrap(N, D, L, n_boot=200)
    out = {"runs": runs, "free_fit": fit, "true_entropy": runs[0]["true_entropy"],
           "all_losses_above_entropy": bool(all(r["gap_to_entropy"] > 0 for r in runs)),
           "fitted_E_below_entropy": bool(fit["E"]["ci95"][1] < runs[0]["true_entropy"])}
    Path(root, "summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    s = main()
    print("runs", len(s["runs"]), "all above H:", s["all_losses_above_entropy"], "H =", round(s["true_entropy"], 4))
    print("free fit E =", round(s["free_fit"]["point"]["E"], 4), "CI", [round(x, 4) for x in s["free_fit"]["E"]["ci95"]],
          "alpha", round(s["free_fit"]["point"]["alpha"], 3), "beta", round(s["free_fit"]["point"]["beta"], 3))
