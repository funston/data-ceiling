#!/usr/bin/env bash
# E3a: error vs number of training examples D, transformer (3M, from scratch) vs structured learner,
# at three grammar sizes K, 3 seeds. D is capped where a grammar runs out of distinct inputs.
# Run after E1 and E2 (do not share the GPU). Structured runs are CPU-only and take seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
declare -A DS=( [K1]="30 100 300 1000" [K2]="30 100 300 1000 3000 10000 30000 100000" \
                [K3]="100 300 1000 3000 10000 30000 100000 300000 1000000" )
for K in K1 K2 K3; do
  for D in ${DS[$K]}; do
    for seed in 0 1 2; do
      for learner in structured transformer; do
        out="results/e3a/${K}/${learner}_D${D}_s${seed}"
        if [ -f "$out/DONE" ]; then echo "skip $out (done)"; continue; fi
        python -m experiments.e3a_grammar --learner "$learner" --K "$K" --D "$D" --seed "$seed" --compile --out "$out"
      done
    done
  done
done
