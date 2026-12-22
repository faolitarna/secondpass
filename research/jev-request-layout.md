# Jev request layout

This note answers the layout question of #13 (Jev Variant): how to send the
100 Candidates of a Query to `typesafe/jev-1.14` on the OpenRouter decisions
endpoint. It also covers the question sentence, the question type, the limits
and the cost of a request, and the reliability of Gruber 2026. The
decisions that came from it are in
`docs/reranker-comparison-design-and-predictions.md`, under "Variants".

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. This research
read all sources between 2026-12-14 and 2026-12-15. "Computed" marks a number
that this research computed from other numbers. "Inference" marks a
conclusion that no source states. "Not verified" marks a claim that this
research did not check in its source. This note has no runs of our own.

## Terms

- **Request**: one call to the decisions endpoint. It has one `state` and a
  map of questions.
- **`state`**: the content that every question of a request reads.
- **Question sentence**: the text in the `instructions` of a question. Jev
  reads it to know what to decide.
- **Question type**: the form of the answer. A `noul` question gets one
  number, the probability of yes. A `score` question gets ordered levels, a
  probability for each level and an expected score.
- **Layout**: how the Candidates of one Query are spread over requests and
  questions. This note uses three layouts:

| Layout | Requests per Query | `state` | Questions |
|---|---|---|---|
| A | 1 | the query | one per Candidate, with the Document text in the question |
| B | 1 | the query and all 100 Documents, keyed | one per Candidate, naming its key |
| C | 100 | the query and one Document | one |

`research/stack.md` and `research/decision-model-scoring.md` already use
layouts A and B. Layout C is new. During the grilling, layouts A, B and C had
the names A1, A3 and A2. Gruber 2026 names its own variants A to D [1]:

| Gruber's variant | What it sends | Layout in this note |
|---|---|---|
| A | one request per Candidate | C |
| B | the query in `state`, one Document in each question | A |
| C | one `choice` question over all Documents | none |
| D | all Documents in `state` | B |

## Example request in layout B

The example shows query `182539` of the Development subset, with 2 of its 100
Candidates. The Document texts are cut. The keys are the Document IDs.

```json
{
  "model": "typesafe/jev-1.14",
  "state": {
    "query": "example of monotonic function",
    "documents": {
      "57443": "Monotonic Function. Monotonic functions are the functions which …",
      "57444": "To solidify our understanding of what a monotonic function is, …"
    }
  },
  "questions": {
    "57443": {"type": "noul", "instructions": "Is document `documents.57443` relevant to the `query`? Relevant means it answers the query or contains information that directly addresses it."},
    "57444": {"type": "noul", "instructions": "Is document `documents.57444` relevant to the `query`? Relevant means it answers the query or contains information that directly addresses it."}
  }
}
```

The response has one answer for each question name, for example
`{"57443": {"noul": 0.97}}` (illustration, not a real answer). The seam
sorts the Candidates by the `noul` value. Ties keep the First stage order.

## Vendor guidance

No vendor describes layout B for ranking. The vendors that give a rerank
recipe use layout C:

- TypeSafe, the maker of Jev, shows its rerank cookbook as "one request per
  candidate · no request sees another" [9].
- Perplexity: "Send one document per request so each document is judged on
  its own text." [10]

The other vendors recommend many questions on one shared input. Their
examples ask several questions about one thing, such as one product photo
[12]. None of them puts many Documents in one input:

- OpenAI: "Include between 1 and 400 questions in a request." [12]
- Microsoft: "Questions that use the same state can share one request." [13]
- Google: "Questions can't see each other" [14].
- TypeSafe: "All questions see the same state and are evaluated
  independently." [8]

Two vendors warn that questions in one request can affect each other:

- Perplexity: "Questions can still affect one another a little through the
  shared `state`, so keep the grouping fixed when you compare runs" [10].
- Cloudflare: "Separate questions in one request should not be assumed to be
  statistically independent" [11].

The research also checked for a decision model named "klev". The OpenRouter catalog of decision models lists
49 models on 2026-12-15 [16]. No model has "klev" in its ID. The nearest IDs
are `jaredpalmer/kev-4b` (Kev, an open decision model) and the
`cloudflare/clef` models (Clef, Cloudflare's decision models).

## Layout B against layout C for Jev

Two public repositories ran layouts B and C with the same code, the same
Candidates and the same question sentence.

`decision-rerank` is the code of Dinzinger et al. [3][4]. It used Jev 1.13,
the BM25 top 100 (`bm25-d100`) and two question sentences. The section
"Question sentence" gives their text. Its result file gives these nDCG@10
values [4]:

| Sentence | Layout | DL 2019 | DL 2020 | USD per 1,000 Queries |
|---|---|---|---|---|
| S1Rank | B | 0.733 | 0.714 | 0.57 to 0.58 |
| S1Rank | C | 0.726 | 0.709 | 1.72 to 1.73 |
| Answer | B | 0.730 | 0.709 | 0.51 to 0.52 |
| Answer | C | 0.711 | 0.681 | 1.66 to 1.67 |

- The differences between layouts B and C are 0.006 to 0.027. The
  repository's paired t-test with Holm correction over 10 tests marks none of
  them as significant [4].
- Layout B used one request of about 12,000 to 14,000 input tokens per Query
  (computed from the input tokens and the requests in [4]).
- The paper reports that layout B ("joint" in the paper) raises nDCG@10 of
  the largest decision models by about 0.01, and lowers it for small decision
  models by up to 0.13 [3]. Jev is one model of several in that paper.

`jev-rerank` compared layout B with up to 30 Documents per request ("batch")
and layout C ("pair") on Jev 1.13 [5]:

| Dataset | Layout C | Layout B |
|---|---|---|
| SciFact test | 0.772 | 0.768 |
| SciFact train | 0.773 | 0.774 |
| NFCorpus test | 0.358 | 0.358 |
| FiQA test | 0.376 | 0.376 |

Ebrahimi et al. put 20 Documents in each request with Jev 1.13 and got lower
values: 0.667 on DL 2019 and 0.672 on DL 2020 for `noul` [2]. They used
another sentence and other settings, so their numbers do not compare
directly with the tables above (inference).

Inference: for Jev, layout B is at least as good as layout C, at about one
third of the cost. The evidence has limits. All of it is from Jev 1.13, and
each setup ran once.

## Position and neighbour effects

In layout B, every question reads all Documents. So a Document's score can
depend on its neighbours and on its position in the list. A ranking needs only
the right order, so this matters in two cases (inference):

1. A position bias: a Document gets another score only because of where it
   sits.
2. Scores from different requests: if the 100 Candidates are split over
   several requests, each request can shift its scores by a different amount.
   With all 100 Candidates in one request, this case cannot occur.

`jev-rerank` measured the first case on SciFact test, with 30 Documents per
request [5]. When it reversed the Candidate order, the scores of single
Documents had a rank correlation of 0.83, and nDCG@10 moved by at most 0.005
[5]. When it sent the same 30 requests again, the scores changed by 0.004 on
average and by at most 0.14. The top Document did not change [5].

## Question sentence

The question sentence is a variable of its own. It can change the result as
much as the layout does (inference from [4]). Microsoft says: "Scores can change based on how you
phrase or order questions and options." [13] In `decision-rerank`, the two
sentences differ by 0.003 to 0.006 in layout B, and by 0.015 to 0.028 in
layout C [4].

These sentences have measured results. The name S1Rank comes from another
reranker project. `decision-rerank` copied its sentence word for word [6].

| Name | Sentence | Measured with |
|---|---|---|
| S1Rank | "Is document `{doc}` relevant to the `query`? Relevant means it answers the query or contains information that directly addresses it." [6] | layouts B and C, TREC DL, Jev 1.13 [4] |
| Answer | "Does document `{doc}` answer the `query`?" [6] | layouts B and C, TREC DL, Jev 1.13 [4] |
| jev-rerank | "Does document `documents.{id}` directly answer or address `query`, including evidence that supports or contradicts it?" [5] | layouts B and C, BEIR, Jev 1.13 [5] |
| Gruber | "Is the passage relevant to the query, meaning it contains information that answers, supports or contradicts it?" [1] | layout C, TREC DL, Jev 1.14 [1] |

In `decision-rerank`, `{doc}` is `documents.D1` to `documents.D100`, with the
labels in First stage order [6]. The Jev Variant uses the S1Rank sentence to
start with something that has a measured result in layout B. It puts the
Document ID in place of `D1` to `D100`. No source measures how this change of
key affects the result.

`decision-rerank` fixes each sentence before any run. A changed sentence gets
a new ID, so old results stay readable [6]. The S1Rank sentence is a
starting point. Nobody has tested it on our data or on Jev 1.14. Its effect
on the result is a question of its own, and a separate experiment can measure
it.

## Question type

Ebrahimi et al. compared three question types with 20 Documents per request
on Jev 1.13 [2]:

| Question type | DL 2019 | DL 2020 |
|---|---|---|
| `noul` | 0.667 | 0.672 |
| `score` | 0.707 | 0.686 |
| `choice` | 0.551 | 0.548 |

Jev rounds the probability of yes to two decimals, so many Candidates get the
same `noul` value [1][6]. Gruber keeps the First stage order for ties [1].

No source measures `score` in layout B with all 100 Candidates. The Jev
Variant uses `noul`. `score` can come later as another Variant.

## Request size, limits and cost

- Jev 1.14 has a default limit of 64k tokens per request and 32k tokens per
  question [7]. The header `TypeSafe-Danger-Zone-Long-Context: true` raises
  both limits to 262k tokens [7].
- TypeSafe: "a request that fits the default limits behaves the same with or
  without it [the header]. Jev gets slower and may become less accurate as a request gets
  longer." [7]
- The OpenRouter guide says that requests with "more than about 32,000 bytes
  of text" run in TypeSafe's long-context mode [15]. This conflicts with the
  TypeSafe page (inference). In our data, 9 of the 10 Development Queries and
  91 of the 97 judged Queries have more than 32,000 bytes of Document text
  (computed). If the OpenRouter guide is right, most of our requests run in
  long-context mode, which TypeSafe calls slower and possibly less accurate.
  #13 (Jev Variant) does not send the header, and a failed request on a size
  limit stops the run.
- Jev 1.14 costs $0.042 per million input tokens. Output tokens cost nothing
  [16].
- A layout B request in `decision-rerank` had about 12,000 to 14,000 input
  tokens [4]. That is well under the default limit (computed).
- Cost of a run in layout B, at $0.57 to $0.58 per 1,000 Queries [4]: about
  $0.006 for the Development subset and about $0.06 for the 97 judged Queries
  (computed).
- Cost in layout C, at $1.67 per 1,000 Queries [1]: about $0.16 for the 97
  judged Queries (computed).

## Reliability of Gruber 2026

Gruber 2026 is a preprint (arXiv, 2026-11-25) by a single author [1]. It says
that "This study received no funding" [1]. "The main tables use one run of
each system on each set" [1]. The paper uses the prices of 2026-11-13 [1]. This research
did not find how often other papers cite it.

- Gruber tested Jev 1.14 only in layout C [1].
- His variant B (layout A) "scored at most level with variant C and was
  slower" [1], where variant C is his one `choice` question. His variant D
  was "never better than variant C" for Perplexity's decision model v1.2 [1]. He reports no Jev run for variants B, C or D.

Inference: Gruber 2026 is a useful single source for Jev 1.14 in layout C. It
is not a reference for layout B. The predictions (H2, H3) in
`docs/reranker-comparison-design-and-predictions.md` take
their Jev numbers from it, so our Jev Variant differs from the source of the
prediction in layout and in sentence.

## Open questions

- Does Jev 1.14 behave like Jev 1.13 in layout B? The runs of #13 (Jev
  Variant) show it, with one run on each subset.
- Do requests over 32,000 bytes run in long-context mode, as the OpenRouter
  guide says [15], or only over 64k tokens, as TypeSafe says [7]?
- Does a Document ID as the key give other scores than `D1` to `D100`?
- How large is the effect of the question sentence on our data?
- Is `score` better than `noul` in layout B?
- The rerank recipe of Liquid, another provider of decision models, uses
  layout C (not verified).
- In Kev, questions in one request and in separate requests give the same
  answers within 4e-6 (not verified).

## Sources

1. https://arxiv.org/abs/2611.35121: J. Gruber, "Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost", 2026. Variants A to D, ties, funding, Table 2 (cost) and Table 14 (nDCG@10).
2. https://arxiv.org/abs/2611.37664: S. Ebrahimi, A. Mirrokni, N. Arabzadeh et al., "A Comparative Reproducibility Study of Jev and Leading Reranking Models", 2026.
3. https://arxiv.org/abs/2610.32318: M. Dinzinger, K. Ghosh Dastidar, M. Granitzer et al., "System One models Are Not Better Rerankers", 2026.
4. https://github.com/KanishkaGD/decision-rerank, `results/results.csv`: rows `rerank` and `significance` for `jev-joint` and `jev-isolated` on `dl19` and `dl20` with `bm25-d100`.
5. https://github.com/hev/jev-rerank, `RESULTS.md` and `hev_rerank/prompt_decisions.yaml`.
6. https://github.com/KanishkaGD/decision-rerank, `src/cdm/phrasings.py` and `src/cdm/rerankers/system_one.py`.
7. https://docs.typesafe.ai/models.md: context length and the long-context header.
8. https://docs.typesafe.ai/concepts/state.md
9. https://docs.typesafe.ai/cookbooks/rerank_typesafe.md
10. https://docs.perplexity.ai/docs/decisions/decisions.md
11. https://developers.cloudflare.com/workers-ai/concepts/decision-models/index.md
12. https://developers.openai.com/api/docs/guides/decisions.md
13. https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision
14. https://aistudio.google.com/docs/decisions-api
15. https://openrouter.ai/docs/guides/community/jev.md
16. https://openrouter.ai/api/v1/models?output_modalities=decisions: the catalog of decision models, read on 2026-12-15.
