#!/usr/bin/env bash
# E2: repeated epochs on FineWeb-Edu. Fixed total budget per size; vary how much of it is unique.
# First: pip install datasets tiktoken && python -m experiments.prep_fineweb --train_tokens 1e9
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.prep_fineweb --check || { echo "FineWeb data incomplete: run python -m experiments.prep_fineweb --train_tokens 1e9"; exit 1; }
TOTAL=1e9  # cut from 2e9 after E0: about 2 days for both sizes on one Spark
for size in 30M 70M; do
  for R in 1 2 4 8 16 40; do
    U=$(python -c "print(int($TOTAL/$R))")
    out="results/e2/${size}_U${U}_R${R}_s0"
    if [ -f "$out/DONE" ]; then echo "skip $out (done)"; continue; fi
    python -m experiments.e2_repeat --size "$size" --unique "$U" --epochs "$R" --compile --out "$out"
  done
done
