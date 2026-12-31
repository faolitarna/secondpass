# secondpass

Experiments on rerankers: models that reorder the Candidates of a First stage.
Learning comes first. AI writes most of the code.

Research question: when does reranking pay off, and which Reranker gives the
best quality per cost and per unit of latency? Sub-question: can a general
decision model replace a dedicated Reranker?

One person runs the experiments on one machine. Saved output formats can
change when the outputs can be regenerated. Preserve recorded paid API calls
unless the owner approves repeating them.

## Commands

- Checks: `mise exec -- ./run-code-checks` (format, lint, complexity,
  types, tests). The tests of `local-bm25-pyterrier` need the `JAVA_HOME`
  that `mise exec` sets. A task is done only when the checks pass.
- Real-data check: a change to the behaviour of `retrieve`, `rerank` or
  `evaluate` is done only after a run on the Development subset, from the
  changed command to `evaluate`. Delete the stale Development files first. The
  owner approves these repeated API calls up to $0.02 per run. Report the
  result and the cost.
- Setup, options and output files: `docs/setup-and-usage.md`.
- Pipeline: `mise exec -- uv run secondpass retrieve|rerank|evaluate
  --subset development|all-judged`. `mise exec` sets `JAVA_HOME` for
  PyTerrier.
- Run Python only through uv. For a one-off script, use
  `uv run --with <package>`.

## Gotchas

- `retrieve`, `rerank` and `evaluate` stop on a stale file and name it.
  Delete that file to redo the work. A code change that changes no recorded
  value needs a delete by hand.
- API calls cost money. Build and test on the Development subset first.
- Heavy libraries (torch, sentence-transformers, PyTerrier) are imported
  inside the function that uses them, so that `--help` stays fast. Keep them
  there.

## Note locations

Write each fact in one place:

- The spec for one task, and the decisions from its grilling: the body of its
  GitHub issue. Comments hold history.
- A hard-to-reverse decision, with its reason and the date: one ADR
  in `docs/adr/`.
- A change to what is measured, a hypothesis or a prediction:
  `docs/reranker-comparison-design-and-predictions.md`, dated.
- Research facts and options: a note in `research/`.
- How the code works: docstrings and comments.
- How to install and run the project: `docs/setup-and-usage.md`.
- What a visitor needs to understand the project and its results:
  `README.md`.
- Commands, gotchas and rules that every session needs: this file.

## Required reading

- `docs/reranker-comparison-design-and-predictions.md` before you change what
  is measured or reported.
- `docs/adr/` for the area you change.
- `GLOSSARY.md` before you name a concept in code or docs.
- `~/Projects/home/coding/coding-standards.md` before you write code, and
  `~/Projects/home/technical-english.md` before you write docs.

## Rules

- Write the hypothesis and the predicted numbers before you run an
  experiment, so that the result cannot shape the prediction.
- Keep all data in `local/`, which git ignores: downloaded datasets,
  non-public content, and the indexes and results built from non-public
  content. The tool can run on any local content.
- Record each dataset with its source and its license.
- Record a decision only when the owner states it. Write the decision, the
  reason and the date in plain words. Do not quote the owner.
- Commit research notes and docs straight to `main`. Code goes through a
  branch and a pull request.

## Issue tracker

The issues are in the GitHub Issues of this repo.

- Read `docs/agents/issue-tracker.md` before you read, create or change an
  issue.
- Read `docs/agents/triage-labels.md` before you set a label.
