#!/usr/bin/env bash
# E1: synthetic world grid. 5 model sizes x 3 corpus sizes, one epoch each, seed 0.
# Estimated 4 to 6 days on one DGX Spark; check the E0 table and trim if needed.
set -euo pipefail
cd "$(dirname "$0")/.."
for tokens in 100e6 300e6 1e9; do
  for size in 3M 10M 30M 70M 150M; do
    out="results/e1/${size}_${tokens}_s0"
    if [ -f "$out/metrics.jsonl" ] && grep -q recall_true_dist "$out/metrics.jsonl" && \
       [ "$(tail -1 "$out/metrics.jsonl" | python -c 'import json,sys;print("recall_true_dist" in json.load(sys.stdin))')" = "True" ]; then
      echo "skip $out (done)"; continue
    fi
    rm -rf "$out"
    python -m experiments.e1_synthworld --size "$size" --tokens "$tokens" --compile --out "$out"
  done
done
