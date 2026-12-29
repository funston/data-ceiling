# Rules for working in this repo

- Never edit, filter or delete files under `results/` by hand. Results are only written by the
  experiment scripts. If a run is bad, say so in the commit message and rerun it.
- Never report a number in the paper that is not computed from a file in `results/`.
- Keep runs resumable: an experiment script must not overwrite a finished run.
- Run `pytest -q tests` before committing code changes.
- Commit results with a message naming the experiment, sizes and seeds.
