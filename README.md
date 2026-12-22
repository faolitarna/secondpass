# secondpass

**When does reranking pay off, and can a general AI model do the job of a
dedicated reranker?**

I want to understand what is possible in media retrieval, and learn its tools
and topics. Search often works in two steps. A fast search finds candidates,
then a slower model, the *reranker*, puts the best ones first. This project
measures what the second step adds, what it costs and how long it takes. I
started with short texts from a public dataset, before any media content.

**[Read the full report →](https://faolitarna.github.io/secondpass/results/all-judged/report.html)**

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/all-judged/quality-dark.png">
  <img src="results/all-judged/quality.png" alt="Mean nDCG@10 on 97 queries: BM25 alone 0.493, BGE reranker 0.710, Cohere 0.729, Jev 0.726, best possible order of the same candidates 0.887." width="680">
</picture>

**Reranking paid off.** All three rerankers clearly improved on BM25, a
keyword search. They closed 55% to 60% of the gap to the best possible order
of the same results (the "oracle" in the chart).

**The general model kept up.** Jev is not a dedicated reranker. It answers
questions about a text, here "is this text relevant?".
The test found no significant difference between Jev and the dedicated
rerankers. This does not prove that they are equal.

## Choice of reranker

Quality is nDCG@10: 1.0 means that the first ten results are in the best
possible order. Time is the median for one query with 100 candidates.

| Option | Quality | API cost per 1,000 queries | Time per query | When I would choose it |
|---|---:|---:|---:|---|
| BM25 alone | 0.493 | $0 | not compared | Simplicity matters more than quality |
| BGE reranker v2 M3, on a laptop | 0.710 | $0 | 2.48 s | Data must stay local, and a wait is fine |
| Cohere Rerank 5 Pro, API | 0.729 | $0.44 | 0.52 s | Default choice for an API |
| TypeSafe Jev 1.14, API | 0.726 | $0.61 | 0.35 s | Speed matters more than a lower API price |

The last column is my reading of the results, not a measurement. A better
reranker is also not always the next step: BM25 found only 54% of the known
relevant texts, and a reranker cannot add the ones it missed.

## Method

```mermaid
flowchart LR
    Q[97 queries] --> S[BM25 search<br>8.8M short texts]
    S --> C[Same 100 candidates<br>per query]
    C --> B[BGE<br>local model]
    C --> R[Cohere<br>rerank API]
    C --> J[Jev<br>decision API]
    B --> E[Quality, cost<br>and time]
    R --> E
    J --> E
```

Each reranker ran three times on the same candidates. People had already
graded the texts for relevance, in the public TREC Deep Learning 2019 and 2020
tests. The comparison uses paired significance tests, corrected for the number
of comparisons.

## Predictions and outcomes

I recorded the predictions before the full runs, so that the results could not
shape them. Most numbers came from a
[published study](https://arxiv.org/abs/2611.35121), not from my own intuition.
These are the main ones:

| Prediction | Outcome |
|---|---|
| Every reranker beats BM25 and closes at least 20% of the gap | Held: 55% to 60% |
| Cohere scores about 0.73 or higher, then Jev about 0.71, then BGE about 0.70 | Partly held: 0.729, 0.726 and 0.710. The order is the same, but the differences are not significant |
| Jev costs about $1.70 per 1,000 queries | Did not hold: $0.61. The final design sends all candidates in one request, and a note before the runs expected $0.60 |
| Jev scores about 0.02 below Cohere, not significant | Held: 0.003 below |

The [design document](docs/reranker-comparison-design-and-predictions.md) has
every prediction, decision and definition.

## Limits

- The experiment covers 97 English queries and one dataset of short web texts.
  It says nothing yet about images, audio or video.
- The dedicated rerankers were possibly trained on related data, which can
  raise their scores. I did not check this.
- The times come from one Apple M1 Pro laptop. The API times include the
  network.

## Work with AI

AI agents wrote most of the code and research notes. I chose the question, the
dataset, the models and the measurements, and approved the design. The
repository keeps this process visible: [research notes](research/),
[design decisions](docs/adr/) and
[closed issues](https://github.com/faolitarna/secondpass/issues?q=is%3Aissue+is%3Aclosed).

## Setup

Ask your AI agent to read [`AGENTS.md`](AGENTS.md) and set up the project. To
do it yourself, follow [Setup and usage](docs/setup-and-usage.md). The code has
an [MIT licence](LICENSE).
