#!/usr/bin/env bash
# E9: separated parts vs one network on two-fact questions. Protocol: protocols/e9_twohop.md
# Store arm: CPU, about 2 minutes per n_q. Transformer arm: 18 runs of 4 to 12 minutes each on the Spark.
# Safe to stop and restart: finished runs (a DONE file) are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { out="$1"; shift; if [ -f "$out/DONE" ]; then echo "skip $out (done)"; return; fi; python -m experiments.e9_twohop "$@" --out "$out"; }
if [ "${1:-}" != "--transformers-only" ]; then
  for q in 2 10 100 1000 10000; do run "results/e9/store_q${q}" --arm store --n_q "$q"; done
fi
if [ "${1:-}" != "--store-only" ]; then
  for size in 3M 10M 30M; do
    for q in 100 1000 10000; do
      run "results/e9/tf_${size}_q${q}_plain_s0" --arm transformer --size "$size" --n_q "$q" --compile
      run "results/e9/tf_${size}_q${q}_cot_s0" --arm transformer --size "$size" --n_q "$q" --cot --compile
    done
  done
fi
