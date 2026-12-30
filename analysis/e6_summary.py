"""Summarise E6: mean test accuracy by examples used, and examples needed to reach 95%.

Reads results/e6/*/*/result.json and writes results/e6/summary.json.
    python -m analysis.e6_summary
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(root: str = "results/e6") -> dict:
    rows = [json.loads(p.read_text()) for p in Path(root).glob("*/*/result.json")]
    curves = defaultdict(lambda: defaultdict(list))
    for r in rows:
        curves[(r["K"], r["learner"])][r["D"]].append((r["D_actual"], r["test_acc"]))
    out = {}
    for (K, learner), byD in sorted(curves.items()):
        pts = []
        for D in sorted(byD):
            used = [u for u, _ in byD[D]]; acc = [a for _, a in byD[D]]
            pts.append({"D": D, "D_used_mean": float(np.mean(used)), "acc_mean": float(np.mean(acc)),
                        "acc_min": float(np.min(acc)), "acc_max": float(np.max(acc)), "n_seeds": len(acc)})
        reach = next((p["D_used_mean"] for p in pts if p["acc_min"] >= 0.95), None)
        out.setdefault(K, {})[learner] = {"curve": pts, "examples_to_95pct_all_seeds": reach}
    for K, v in out.items():
        a, p = v.get("active", {}).get("examples_to_95pct_all_seeds"), v.get("structured", {}).get("examples_to_95pct_all_seeds")
        v["ratio_passive_over_active"] = (p / a) if a and p else None
    Path(root, "summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    s = main()
    for K, v in s.items():
        print(K, "passive:", v["structured"]["examples_to_95pct_all_seeds"], "active:", v["active"]["examples_to_95pct_all_seeds"],
              "ratio:", v["ratio_passive_over_active"])
