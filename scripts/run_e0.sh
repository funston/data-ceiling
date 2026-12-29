#!/usr/bin/env bash
# E0: throughput calibration (about 30 minutes). Run first; every later budget uses its table.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m experiments.e0_throughput --sizes 10M 50M 150M --dtypes bf16 --out results/e0
