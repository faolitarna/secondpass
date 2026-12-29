# secondpass

Decision models are new, and the usual examples are routing a ticket or checking
whether a text is safe. I wanted to see what happens when one has to sort search
results.

I tested one against two dedicated rerankers, models that move the best results
of a keyword search to the top. It nearly tied with the better one, and it was
the fastest of the three.

<h3 align="center"><a href="https://faolitarna.github.io/secondpass/results/all-judged/report.html">📊 Read the full report →</a></h3>

## Results

<table><tr><td>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/all-judged/quality-dark.png">
  <img src="results/all-judged/quality.png" alt="Mean nDCG@10 on 97 queries: BM25 0.493, BGE 0.710, Cohere 0.729, Jev 0.726, oracle 0.887." width="720">
</picture>
</td></tr></table>

nDCG@10 scores the first ten results from 0 to 1. BM25 is the keyword search. The
oracle is the best possible order of the same 100 documents.

- Every reranker closes 55% to 60% of the gap between BM25 and the oracle. The
  differences between them are not statistically significant.
- Reranking also does damage: it lowered the score of 10 to 14 of the 97 queries.
- BM25 found only 54% of the known relevant documents. No reranker can add the
  rest.

## Choice of reranker

| Option | nDCG@10 | API cost per 1,000 queries | Median latency | Good fit |
|---|---:|---:|---:|---|
| BM25 alone | 0.493 | $0 | not compared | No added latency is acceptable |
| BGE Reranker v2 M3, local | 0.710 | $0 | 2.48 s | Data must stay on your machine |
| Cohere Rerank 5 Pro, API | 0.729 | $0.44 | 0.52 s | Cost matters more than latency |
| TypeSafe Jev 1.14, decision model, API | 0.726 | $0.61 | 0.35 s | Latency matters more than cost |

Jev cost $0.61 because one request holds all 100 candidates. In
[an earlier study](https://arxiv.org/abs/2611.35121), one request for each
candidate cost about $1.70.

## Method

```mermaid
---
config:
  flowchart:
    curve: linear
    padding: 28
    nodeSpacing: 56
    rankSpacing: 64
    wrappingWidth: 400
---
flowchart TD
    Q["<b>97 test queries</b><br>TREC Deep Learning 2019 and 2020"] --> S["<b>BM25 search</b><br>8.8M MS MARCO documents"]
    S --> C["<b>Top 100 candidates</b><br>for each query"]
    C --> B["<b>BGE Reranker v2 M3</b><br>local reranker"]
    C --> R["<b>Cohere Rerank 5 Pro</b><br>reranker API"]
    C --> J["<b>TypeSafe Jev 1.14</b><br>decision model API"]
    B --> E["<b>Evaluation</b><br>nDCG@10, cost, latency"]
    R --> E
    J --> E

    classDef default fill:#D4D4D2,stroke:#D4D4D2,stroke-width:3px,color:#111111
    classDef focus fill:#2B2B2A,stroke:#F2F2F0,stroke-width:3px,color:#FFFFFF
    classDef bge fill:#255CA7,stroke:#255CA7,stroke-width:3px,color:#FFFFFF
    classDef cohere fill:#AD4C15,stroke:#AD4C15,stroke-width:3px,color:#FFFFFF
    classDef jev fill:#007563,stroke:#007563,stroke-width:3px,color:#FFFFFF
    linkStyle default stroke:#7A7A78,stroke-width:3px
    class E focus
    class B bge
    class R cohere
    class J jev
```

The queries and their human relevance grades come from TREC Deep Learning, a
public search benchmark. Each reranker ran three times. The
[design document](docs/reranker-comparison-design-and-predictions.md) holds the
predictions made before the full runs.

## Limits

97 queries and short English web texts can hide a small difference between the
rerankers. BGE ran on an Apple M1 Pro laptop, and the API latency includes the
network. The dedicated rerankers may have trained on related data; I did not
check.

## Setup

Built with AI agents. Point yours at [AGENTS.md](AGENTS.md), or follow
[Setup and usage](docs/setup-and-usage.md). The background reading is in
[research](research/). [MIT licence](LICENSE).
