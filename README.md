# data-ceiling

Experiments for the paper *The Data Ceiling: Why Scaling Laws Imply Their Own Limit, and Why
Structure Comes Next*. Each experiment tests a claim from the paper and writes plain JSON-lines
results that the paper's figures and tables are built from. Nothing in `results/` is edited by
hand.

| # | Experiment | Claim tested | Status |
|---|---|---|---|
| E0 | Throughput calibration | Budget for the rest | Code ready |
| E1 | Synthetic world with known entropy and Zipf-distributed facts | Loss floor, rare-fact floor, cost of approaching the floor | Code ready |
| E2 | Repeated epochs on a fixed slice of FineWeb-Edu | Data ceiling on real text | Code ready |
| E3a | In-distribution scaling on a compositional grammar of tunable size K | Structure changes the data exponent | Code ready |
| E3b | SCAN, COGS and Omniglot generalization splits | Out-of-distribution composition | Not started |
| E4 | Self-training with and without a verifier | No free data | Not started |
| E5 | Refit of published fits and the Pythia suite | Knowledge saturates with frequency | Not started |
| E7 | Fact store and retrieval vs more data, on E1's world | Memory, not more data, lifts rare-fact recall | Code ready; store arm done |
| E6 | Active vs passive examples on the E3a grammars, prior held fixed | Choosing your data changes the data curve | Code ready (CPU) |
| E9 | Separated parts (store + mined rule) vs one network on two-fact questions | Section 10: separation composes with less data and fewer bits | Code ready; protocol in `protocols/e9_twohop.md` |

## Setup on the DGX Spark

```bash
git clone https://github.com/funston/data-ceiling && cd data-ceiling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # use NVIDIA's PyTorch build for GB10 if pip's wheel lacks it
pytest -q tests                   # about 3 minutes on CPU, faster on GPU
```

## Running

1. `scripts/run_e0.sh` (about 30 minutes). Commit `results/e0/throughput.jsonl`.
2. `scripts/run_e1.sh` (several days; safe to stop and restart, finished runs are skipped).
   Commit `results/e1/*/{world.json,config.json,metrics.jsonl}` as runs finish.
3. E2: `pip install datasets tiktoken`, then `python -m experiments.prep_fineweb --train_tokens 1e9`, then `scripts/run_e2.sh`.
4. E3a (after E1 and E2 finish): `scripts/run_e3a.sh`. Each run writes `result.json`; the structured learner's prior is reported in compressed bits (`prior_bits`).
5. E6 (CPU only, minutes): `scripts/run_e6.sh`.
6. E7: `nohup scripts/run_e7.sh --after-e2 > e7.log 2>&1 &` waits for E2 to finish, then runs (about 4 GPU hours).
7. E9: `scripts/run_e9.sh` (store arm on CPU in minutes, then 18 transformer runs of 4 to 12 minutes each). `--store-only` or `--transformers-only` runs one half.

Long runs are best inside `tmux` or `nohup` so they survive a closed terminal.

## What each run writes

- `config.json`: model and training settings, non-embedding parameter count, device, torch version.
- `metrics.jsonl`: training loss every 50 steps; evaluation rows with `loss_fresh` (loss on new
  documents from the true distribution), `loss_train_docs`, and recall by how often a person
  appeared in the corpus (`recall_0`, `recall_1`, `recall_2-3`, `recall_4-7`, `recall_8+`,
  `recall_true_dist`). Every row carries tokens seen and FLOPs (6ND).
- E1 also writes `world.json`: the exact true entropy per token, the corpus floor (Theorem 3),
  the once-seen fraction (Good-Turing missing mass) and corpus statistics.

## Fitting

`python -m analysis.fit_scaling runs.csv` fits L = E + A/N^alpha + B/D^beta with bootstrap
intervals and reports the compute-optimal exponent and the cost of halving the reducible gap.
