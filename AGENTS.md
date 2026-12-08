# secondpass

Experiments on rerankers: models that reorder the candidates of a first search
pass.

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

  The MVP uses all three. The owner: "i'd like 3, makes sense to learn
  all". The models (2026-12-08):

  1. Local: `BAAI/bge-reranker-v2-m3`, a classic encoder cross-encoder.
     The owner: "let's try the bge reranker then".
  2. Rerank endpoint: `cohere/rerank-5-pro`. The owner: "let's take
     rerank-5-pro".
  3. Decisions endpoint: `typesafe/jev-1.14`. One request per query: the
     query is the `state`, with one `noul` (yes/no) question per candidate.
     The candidates are sorted by the probability of yes. The owner: "let's
     start with jev".

  Known bias: the dedicated rerankers were likely trained on MS MARCO (not
  checked), so TREC DL likely favors them. The owner accepts it: "in the future run it on video
  descriptions, then it will be fair".
- Each reranker reorders the top 100 candidates of the first stage.
- The content comes from existing datasets with relevance labels.
- The dataset is TREC DL 2019 and 2020 together: 97 judged queries
  (`msmarco-passage/trec-dl-2019/judged` and
  `msmarco-passage/trec-dl-2020/judged`) over the 8.8M MS MARCO passages.
  The results are pooled over all 97 queries. Grades 2 and 3 count as
  relevant in binary measures; nDCG@10 uses the grades 0 to 3. The owner
  chose by the text shape, short queries and short documents: "shape more
  important, domain can be mapped later". On TREC DL: "I'm fine with using
  it." On the years: "just combine everything". (2026-12-08)

## Research items

Research items are GitHub issues. Each one ends in a note in `research/`. A
note lists facts and options. The owner chooses in #5 (Define the MVP).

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
