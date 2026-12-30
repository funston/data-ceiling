#!/usr/bin/env bash
# E7: memory versus more data for rare facts, on E1's world and 100M-token corpus.
# The fact-store arm is CPU-only; the retrieval arm trains small transformers (about 4 GPU hours).
# With --after-e2 it first waits until scripts/run_e2.sh has finished, so it can be queued now.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = "--after-e2" ]; then
  while pgrep -f run_e2.sh > /dev/null; do sleep 300; done
  echo "E2 finished at $(date); starting E7"
fi
run() { out="$1"; shift; if [ -f "$out/DONE" ]; then echo "skip $out (done)"; return; fi; python -m experiments.e7_memory "$@" --out "$out"; }
run results/e7/store_100M --arm store
for size in 3M 10M 30M; do
  for k in 3 1; do run "results/e7/retrieval_${size}_k${k}_s0" --arm retrieval --size "$size" --k "$k" --compile; done
done
run results/e7/retrieval_3M_k8_s0 --arm retrieval --size 3M --k 8 --compile
