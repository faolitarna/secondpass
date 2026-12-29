# secondpass

secondpass compares three rerankers by quality, cost and latency.

Keyword search is fast, but it can rank relevant documents too low. A reranker
scores each of the top documents, the *candidates*, against the query and sorts
them again. This adds latency, and an API reranker also costs money. The
experiment asks two questions:

1. When is the better order worth the cost and latency?
2. Can a **decision model** replace a dedicated reranker? A dedicated reranker
   only scores relevance. A decision model answers different kinds of questions
   about a text and gives each answer a probability.

<h3 align="center"><a href="https://faolitarna.github.io/secondpass/results/all-judged/report.html">📊 Read the full report →</a></h3>

## Results

<table><tr><td>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/all-judged/quality-dark.png">
  <img src="results/all-judged/quality.png" alt="Mean nDCG@10 on 97 queries: BM25 0.493, BGE 0.710, Cohere 0.729, Jev 0.726, oracle 0.887." width="720">
</picture>
</td></tr></table>

The chart shows nDCG@10, which scores the order of the first ten documents from
0 to 1. BM25 is the keyword search. The oracle is the best possible order of the
same candidates.

- Each reranker closes 55% to 60% of the gap between BM25 and the oracle.
- The differences between the three rerankers are not statistically
  significant.
- Reranking does not help every query. It lowered the score of 10 to 14 of the
  97 queries, depending on the reranker.

## Choice of reranker

| Option | nDCG@10 | API cost per 1,000 queries | Median latency | Good fit |
|---|---:|---:|---:|---|
| BM25 alone | 0.493 | $0 | not compared | No added latency is acceptable |
| BGE reranker v2 M3, local | 0.710 | $0 | 2.48 s | Data must stay on your machine |
| Cohere Rerank 5 Pro, API | 0.729 | $0.44 | 0.52 s | Cost matters more than latency |
| Jev 1.14, decision model, API | 0.726 | $0.61 | 0.35 s | Latency matters more than cost |

A better reranker is not always the next step. BM25 found only 54% of the known
relevant documents, and a reranker cannot add the others.

## Limits

- The dataset has 97 queries and short English web texts. The experiment did
  not test images, audio or video.
- A difference that is not significant does not prove equal quality. A larger
  test could show a small difference.
- All rerankers sort the same 100 BM25 candidates. Another search can change
  the results.
- The dedicated rerankers possibly learned from related data. The experiment
  did not check this.
- BGE ran on an Apple M1 Pro laptop. The API latency includes the network.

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

TREC Deep Learning is a public search benchmark. Its human graders scored how
relevant the documents are to each query. MS MARCO is the document collection
of the benchmark. Each reranker sorted the same candidates three times.

## Expected and measured results

The [design document](docs/reranker-comparison-design-and-predictions.md)
recorded the expected values before the full runs. Most come from
[Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost](https://arxiv.org/abs/2611.35121)
(J. Gruber, 2026). That study tested similar models on the same dataset.

| Measure | Expected | Measured |
|---|---:|---:|
| Closed gap between BM25 and the oracle | at least 20% | 55% to 60% |
| nDCG@10 of Cohere, Jev and BGE | about 0.73 or higher, 0.71, 0.70 | 0.729, 0.726, 0.710 |
| Jev cost per 1,000 queries | about $1.70 | $0.61 |

Jev cost less because one request held all 100 candidates. Gruber sent one
request for each candidate.

## Why this experiment

Decision models are new, and the usual examples are routing a ticket or checking
whether a text is safe. I wanted to see what happens when one has to sort search
results. It nearly tied with the best dedicated reranker, and it was the fastest
of the three.

Built with AI agents. Their instructions are in [AGENTS.md](AGENTS.md), and the
reading behind the experiment is in [research](research/).

## Setup

Ask your AI agent to read [`AGENTS.md`](AGENTS.md) and set up the project. To
do it yourself, follow [Setup and usage](docs/setup-and-usage.md). The code has
an [MIT licence](LICENSE).
