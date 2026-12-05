# secondpass

Experiments on rerankers: models that reorder the candidates of a first search
pass.

## Status

The framing is settled. The dataset research is done: see
`research/candidate-datasets.md`. The evaluation research is done: see
`research/measuring-rerankers.md`. The research on stack and the primer comes
next. No code yet. The MVP is defined after the research, in #5 (Define the
MVP).

## Goal

Learn how BM25 and rerankers work by building a simple pipeline. It reranks
BM25 results with 2 or 3 rerankers on one dataset and shows the measured
results. Learning comes first. AI writes most of the code.

## Research question

When does reranking pay off, and which reranker gives the best quality per cost
and per unit of latency?

Sub-question: can a general decision model replace a dedicated reranker?

## Settled decisions

Add a line here only when the owner states the decision. Quote the owner's
words, with the date.

- The first stage is BM25.
- The candidate rerankers are:
  1. A local open cross-encoder.
  2. A dedicated reranker through the OpenRouter rerank endpoint.
  3. A decision model through the OpenRouter decisions endpoint, used as a
     relevance scorer. The owner: "I don't want openai api at all."
     (2026-12-05)

  The MVP picks 2 or 3 of them.
- Each reranker reorders the top 100 candidates of the first stage.
- The content comes from existing datasets with relevance labels.

## Open research items

Each item is a GitHub issue. A research note lists facts and options. The owner
chooses in #5 (Define the MVP).

- Datasets: done, see `research/candidate-datasets.md`.
- Evaluation: done, see `research/measuring-rerankers.md`.
- Stack: the tools for BM25, rerankers and evaluation.
- Primer: how BM25 and cross-encoders work.

## Terms

- **Query**: a text search request.
- **Document**: one item that the search can return.
- **First stage**: the search that selects the candidates. Here it is BM25.
- **Candidate**: a document that the first stage returns for a query.
- **Reranker**: a model that gives each candidate a new score for the query.
- **Arm**: one reranker setting that an experiment compares.

## Rules

- Write the hypothesis and the predicted numbers of an experiment before you
  run it.
- At each milestone, write a short note on what was surprising.
- The tool can run on any local content. Keep non-public content, its results
  and its indexes in `local/`. Git ignores this folder.
- Record each dataset, its source and its license.
- Run Python only through uv. For a one-off script, use
  `uv run --with <package>`.
- Do not commit API keys.
- Keep the project free of ties to any employer: no company or brand names.

## Agent skills

### Issue tracker

Issues live in the GitHub Issues of this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

The default labels: needs-triage, needs-info, ready-for-agent, ready-for-human
and wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.
