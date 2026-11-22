# secondpass

Experiments on rerankers: models that reorder the candidates of a first search
pass.

## Status

The framing is settled. Research comes next. No code and no data yet. The MVP
is defined after the research, in its own issue.

## Goal

Learn how BM25 and rerankers work, and publish a write-up with measured results.
Learning comes first. AI writes most of the code.

## Research question

When does reranking pay off, and which reranker gives the best quality per cost
and per unit of latency?

Sub-question: can a general decision model replace a dedicated reranker?

## Settled decisions

- The first stage is BM25.
- The project compares three rerankers:
  1. A local open cross-encoder.
  2. A dedicated reranker through the OpenRouter rerank endpoint.
  3. The OpenAI Decisions API, used as a relevance scorer.
- Each reranker reorders the top 100 candidates of the first stage.
- The content comes from existing datasets with relevance labels.

## Open research items

Each item is a GitHub issue. Do not pick an answer before the research is done.

- Datasets: what exists, what is inside, and the license.
- Evaluation: how search quality is measured, and what each metric shows.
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
- The published results use only datasets whose license allows publication.
  Record each dataset, its source and its license.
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
