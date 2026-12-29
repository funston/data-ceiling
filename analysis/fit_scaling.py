"""Fit L(N, D) = E + A / N^alpha + B / D^beta with bootstrap confidence intervals.

Follows Hoffmann et al. (2022) and the Besiroglu et al. (2024) replication: parameters are
fitted in log space, L = LSE(a - alpha log N, b - beta log D, e), with a Huber loss on
log-loss residuals, minimised by L-BFGS from a grid of starting points.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _pred_log(theta, logN, logD):
    a, b, e, alpha, beta = theta
    return logsumexp(np.stack([a - alpha * logN, b - beta * logD, np.full_like(logN, e)]), axis=0)


def _huber(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))


def fit(N, D, L, delta: float = 1e-3, inits=None) -> dict:
    logN, logD, logL = np.log(N), np.log(D), np.log(L)

    def obj(theta):
        return _huber(_pred_log(theta, logN, logD) - logL, delta).sum()

    best = None
    grid = itertools.product([0, 5, 10, 15, 20, 25], [0, 5, 10, 15, 20, 25], [-1, -0.5, 0, 0.5, 1],
                             [0, 0.5, 1, 1.5, 2], [0, 0.5, 1, 1.5, 2])
    if inits is not None:
        grid = inits
    for init in grid:
        r = minimize(obj, np.array(init, float), method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    a, b, e, alpha, beta = best.x
    return {"theta": [float(t) for t in best.x], "E": float(np.exp(e)), "A": float(np.exp(a)), "B": float(np.exp(b)),
            "alpha": float(alpha), "beta": float(beta), "objective": float(best.fun)}


def bootstrap(N, D, L, n_boot: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    point = fit(N, D, L)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(L), len(L))
        draws.append(fit(N[i], D[i], L[i], inits=[point["theta"]]))
    out = {"point": point}
    for k in ["E", "A", "B", "alpha", "beta"]:
        v = np.array([d[k] for d in draws])
        out[k] = {"se": float(v.std(ddof=1)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
    g = np.array([d["alpha"] * d["beta"] / (d["alpha"] + d["beta"]) for d in draws])
    out["gamma_compute_optimal"] = {"point": point["alpha"] * point["beta"] / (point["alpha"] + point["beta"]),
                                    "ci95": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]}
    out["halving_cost_factor"] = {"point": float(2 ** (1 / out["gamma_compute_optimal"]["point"])),
                                  "ci95": [float(2 ** (1 / out["gamma_compute_optimal"]["ci95"][1])),
                                           float(2 ** (1 / out["gamma_compute_optimal"]["ci95"][0]))]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="CSV with columns N, D, L (parameters, tokens, loss)")
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    N = np.array([float(r["N"]) for r in rows]); D = np.array([float(r["D"]) for r in rows])
    L = np.array([float(r["L"]) for r in rows])
    res = bootstrap(N, D, L, args.n_boot)
    s = json.dumps(res, indent=2)
    print(s)
    if args.out:
        open(args.out, "w").write(s)


if __name__ == "__main__":
    main()
