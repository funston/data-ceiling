#!/usr/bin/env bash
# E1: synthetic world grid. 5 model sizes x 3 corpus sizes, one epoch each, seed 0.
# Estimated several days on one DGX Spark; check the E0 table and trim if needed.
# Safe to stop and restart: finished runs (with a DONE file) are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
for tokens in 100e6 300e6 1e9; do
  for size in 3M 10M 30M 70M 150M; do
    out="results/e1/${size}_${tokens}_s0"
    if [ -f "$out/DONE" ]; then echo "skip $out (done)"; continue; fi
    python -m experiments.e1_synthworld --size "$size" --tokens "$tokens" --compile --out "$out"
  done
done
