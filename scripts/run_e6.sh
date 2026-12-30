#!/usr/bin/env bash
# E6: does choosing your own examples change the data curve, with the prior held fixed?
# Structured learner on the E3a grammars: passive (random examples) vs active (asks its own
# questions), same prior, same test sets. CPU only; a few minutes in total.
set -euo pipefail
cd "$(dirname "$0")/.."
for K in K1 K2 K3; do
  for D in 5 10 20 30 50 100 150 200 300 500 1000 2000 3000 10000; do
    for seed in 0 1 2; do
      for learner in structured active; do
        out="results/e6/${K}/${learner}_D${D}_s${seed}"
        if [ -f "$out/DONE" ]; then echo "skip $out (done)"; continue; fi
        python -m experiments.e3a_grammar --learner "$learner" --K "$K" --D "$D" --seed "$seed" --out "$out" > /dev/null
      done
    done
  done
done
