# Decision-model scoring

This note answers #7 (Research: a decision model as a relevance scorer). It
explains how a general decision model scores the candidates of the first
stage, and how that differs from a cross-encoder. It gives background for
reranker 3 in #5 (Define the MVP). It also gives background for the
sub-question in `AGENTS.md`: can a general decision model replace a dedicated
reranker?

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. This research
read all sources on 2026-12-08. "Computed" marks a number that this research
computed from other numbers. "Inference" marks a conclusion that no source states.
"Illustration" marks an example input that this research wrote and did not
send to any model. This note has no measured runs.

## Terms

`research/cross-encoder-reranking.md` explains transformers, attention,
tokens, logits, bi-encoders, cross-encoders and the input limit.
`research/measuring-rerankers.md` defines nDCG@10. This note adds:

- **Generative model**: a general language model that writes text one token
  at a time, such as the open-weight Qwen4-35B-A3B [15]. The papers in this
  note call it an LLM.
- **Decision model**: a model that takes typed questions about some content
  and returns typed answers with probabilities. It does not write text [4][7].
  The OpenRouter decisions endpoint serves decision models [5].
- **State**: the content that a decision model answers questions about. On
  the decisions endpoint, it is a field of the request [5].
- **Causal attention**: attention in which each token takes information only
  from the tokens before it. Generative models use it [12].
- **Prompt**: the text instruction and content that a generative model reads.
- **Zero-shot**: used for a task without training on examples of that task.
- **Parameter**: one learned weight of a model. The size of a model is its
  number of parameters. "9B" means 9 billion parameters.
- **Log-probability**: the logarithm of the probability that a model gives to
  one token or one text.
- **Model run**: one pass of a model over one input, which gives one answer.
- **Pointwise scoring**: the model scores each candidate in its own model
  run, and it does not see the other candidates [9].
- **Pairwise scoring**: each model run holds two candidates, and the model
  says which one is more relevant [9].
- **Setwise scoring**: one model run holds a set of candidates, and the
  model picks the most relevant one, or the most and the least relevant
  [18][28].
- **Listwise scoring**: one model run holds several candidates, and the model
  returns them in a new order [8][9].
- **Reasoning reranker**: a generative model that writes a reasoning chain
  before its answer [20][21].
- **Permutation**: a new order of the candidates, written as a list of their
  identifiers.
- **Relevance level**: one of an ordered set of labels, such as "Not
  Relevant", "Somewhat Relevant" and "Highly Relevant" [3].
- **Expected relevance**: the sum, over all relevance levels, of the level
  number times its probability [3][4].
- **Calibration**: the match between a probability and the real rate. If a
  model is calibrated, about 90% of the pairs that it scores 0.9 are
  relevant.
- **Context window**: the name of the input limit for generative models and
  decision models. It is the most tokens that the model reads in one request.
- **Layout A and layout B**: the two ways to send candidates to the decisions
  endpoint that `research/stack.md` compares. Layout A puts one candidate in
  each question. Layout B puts the query and all 100 candidates in the
  `state`. `research/jev-request-layout.md` adds layout C: one request for
  each candidate, with the query and that candidate in the `state`.

## From a question to a score

A cross-encoder gives a logit from a classification layer. A generative model
writes text. So a generative model needs an extra method to turn its answer
into a number. The papers use four methods.

- **Probability of "yes".** monoT5 is a reranker of Nogueira et al. that
  writes the word "true" or "false" [1]. It reads "Query: q Document: d
  Relevant:". The score comes from "the logits of these target words" [1].
  Nogueira et al. trained monoT5 on MS MARCO for this task [1]. A zero-shot
  generative model can use the same idea with the tokens "Yes" and "No" [3].
  Rank1, a reasoning reranker, also ends with "true" or "false", but it
  writes a reasoning chain first [20]. Its score is probably the probability
  of "true" (inference).
- **Query likelihood.** UPR, the method of Sachan et al., computes "the
  probability of the input question conditioned on a retrieved passage" [2].
  A relevant passage makes the query more probable.
- **Relevance levels.** Zhuang et al. 2023 give the model several relevance
  levels and read the probability of each level. The score is the expected
  relevance [3]. On eight BEIR sets, three levels give a mean nDCG@10 of
  0.4992, and yes/no gives 0.4770 [3].
- **A number as text.** The model writes a label or a number. The direct
  label "tends to introduce ties between documents" and ranks worse than the
  log-probability methods [3]. On a fine scale, the most likely label is a
  usable score. With it, the gap between pointwise and listwise scoring is
  "statistically insignificant for many LLM-benchmark dataset combinations"
  [22]. A fine scale still gives ties. A scale from 0 to 10 has 11 labels, so
  at least one label holds 10 of 100 candidates (computed).

The first three methods need log-probabilities. Zhuang et al. 2023 assume
access to them, and note that this "might not always be true for many
proprietary LLMs" [3]. PRP (Pairwise Ranking Prompting, the method of Qin et
al.) also says that pointwise methods "will not work for generation API" [9].
This holds for the three log-probability methods. A label on a fine scale
needs no log-probabilities [22].

**Decision models.** A decision model returns the probabilities directly.
Zhuang et al. 2026 describe the `score` question [4]. It takes a question,
ordered relevance levels and a state. It returns "a probability for each level
directly, rather than token likelihoods or generated labels" [4].
`research/stack.md` lists the question types of the endpoint and their answer
fields. For Jev, the TypeSafe decision model, a `noul` answer is "The
probability of yes" [7].

In the API reference, a `score` answer has the probabilities 0, 0.01 and
0.99 for the levels 0, 1 and 2, and the score 1.99 [6]. This is the expected
relevance: 0 × 0 + 1 × 0.01 + 2 × 0.99 = 1.99 (computed). So the `score`
question uses the same formula as the relevance-level method of Zhuang et al.
2023, without access to log-probabilities (inference).

The public docs do not say how a decision model computes its probabilities
inside the model. The docs fields of `noul` and `score` read "N/A" [5]. The
Jev guide says only: "It returns probabilities" [7].

**Worked example (illustration).** Query 36 is "A deficiency of vitamin B12
increases blood levels of homocysteine." Document 11705328 is "Randomized trial
of folic acid supplementation and serum homocysteine levels." In
`research/cross-encoder-reranking.md`, it is at rank 6 after BM25 and has the
cross-encoder logit 0.283. A decision model can get this pair in two forms:

- A `noul` question: "Is the document relevant to the query?" The answer is
  one number from 0 to 1, the probability of yes [7].
- A `score` question with the levels "Not Relevant", "Somewhat Relevant" and
  "Highly Relevant". The answer is three probabilities and their expected
  relevance, from 0 to 2 [6].

In both forms, the `state` holds the query and the document. The input of the
`score` form can look like this (illustration; the field names follow [6]):

```
state:     "Query: A deficiency of vitamin B12 increases blood levels of
            homocysteine.
            Document: Randomized trial of folic acid supplementation and
            serum homocysteine levels. …"
question:  type: score
           instructions: "How relevant is the document to the query?"
           criteria: ["Not Relevant", "Somewhat Relevant", "Highly Relevant"]
```

The "…" stands for the abstract of the document.

Both answers are a probability or a value on a fixed scale. The logit of the
cross-encoder has no fixed scale (inference). This note does not give the
score of this pair, because this research sent no requests.

## Pointwise and listwise scoring

**Pointwise.** A pointwise scorer reads each candidate in its own model run.
For 100 candidates, it needs 100 model runs [8]. The runs do not depend on each
other, so they can run in parallel (inference). The scores must be comparable
across candidates. PRP says that pointwise methods require "calibrated
pointwise predictions so that they can be used for comparisons in sorting"
[9].

On the decisions endpoint, all questions in one request are answered in
parallel and cannot see each other's answers (`research/stack.md`). So layout
A, with one question for each candidate, is pointwise scoring, also when one
request holds all 100 questions (inference). In layout B, every question reads
all candidates in the `state`, so its score can depend on the other
candidates (inference). `research/jev-request-layout.md` gives the measured
effect for Jev.

**Pairwise.** A pairwise scorer compares two candidates in one run. PRP-Allpair
compares all pairs, with "costly O(N²) calls" [9]. For 100 candidates, that
is 4,950 pairs, or 9,900 runs if each pair goes in both orders (computed).
Faster variants use a sorting algorithm [9]. The decisions endpoint has no
question type for a pair, but a `choice` question could hold two candidates
(inference).

**Setwise.** A setwise scorer shows a set of candidates in one run, and the
model picks the most relevant one. A sort uses this pick as its comparison
step, so setwise scoring needs fewer model runs than pairwise scoring [18].
DualEnd, a setwise method of Li et al., puts all candidates in each run. The
model picks the most and the least relevant candidate, so 50 runs rank 100
candidates [28].

**Listwise.** A listwise scorer reads several candidates in one prompt and
writes a permutation. RankGPT, the listwise method of Sun et al., asks for a
format "such as [2] > [3] > [1] > etc." [8]. RankGPT gives no score for each
candidate. It "ranks passages directly without producing an intermediate
relevance score" [8].

FIRST, a listwise model of Reddy et al., reads the order from the logits of
the first identifier that it writes [19]. So a listwise run can also give a
value for each candidate (inference from [19]).

RankGPT does not put 100 candidates in one prompt: "ChatGPT cannot manage 100
passages at a time" [8]. RankGPT uses a sliding window of 20 candidates with a
step of 10 [8]. It starts at the end of the list and moves to the front, so a
strong candidate can move up through several windows [8]. With these numbers,
9 windows cover 100 candidates (computed). The RankGPT cost table gives "10
requests", which are 10 model runs [8]. This research did not find the reason
for the difference.

**Model runs for 100 candidates.**

| Method | Model runs | Tokens per run |
|---|---|---|
| Pointwise | 100 [8] | one query and one candidate |
| Pairwise, all pairs | 9,900 (computed) | one query and two candidates |
| Setwise, DualEnd | 50 [28] | one query and the candidates not yet ranked (inference) |
| Listwise, RankGPT | 10 [8] | one query and 20 candidates |

RankGPT measured the cost of listwise scoring with gpt-3.5-turbo: 19,960
tokens and $0.040 for each query, in 10 model runs [8]. Listwise reads each
candidate in about two windows, so it reads more tokens than one pointwise
pass (inference from [8]). DualEnd needs few model runs, but each run reads
many candidates. If each run removes the two picked candidates, DualEnd reads
100 + 98 + … + 2 = 2,550 candidates in total, and RankGPT reads 9 × 20 = 180
(inference).

**Weaknesses of listwise scoring.**

- **Start order.** The performance "is highly sensitive to the initial
  passage order" [8]. PRP reports that "ranking metrics can drop by more than
  50% when the input document order changes" [9]. Tang et al. say that the
  quality varies with "nuisance positional factors such as prompt order and
  input length" [10]. Qiao et al. found that passages at the end of the
  input "are less likely to be moved to top positions" [24]. A fine-tuned
  model is more stable: RankZephyr "retains its effectiveness with shuffled
  inputs" [23].
- **Bad output.** The model can leave out candidates or repeat them [9].
  RankGPT appends "the missing passages in their original order" [8].
  RankVicuna found that "about 12% of the outputs were malformed" in its
  training data from RankGPT [11]. RankZephyr, a fine-tuned model, makes
  fewer errors. With a window of 20 and a step of 10, 99.78% of the outputs
  of RankZephyr are valid [23].
- **Model size.** PRP found that "listwise prompting almost always fails on
  moderate LLMs" [9]. This was a test of prompting without training.
  RankZephyr and FIRST are fine-tuned listwise models with 7B parameters
  [19][23].
- **The endpoint.** The decisions endpoint has no question type that returns
  a permutation (`research/stack.md`). So listwise scoring in the sense of
  RankGPT needs a generative model (inference).

**Worked example (illustration).** A listwise prompt for query 36 holds the
query and 20 numbered candidates, for example "[1] …" to "[20] …". The first
window holds BM25 ranks 81 to 100, and the last window holds ranks 1 to 20.
Document 11705328 has BM25 rank 6, so the model reads it only in the last
window (computed). The answer is a list, such as "[6] > [2] > …", and has no
score for the document (inference).

## Decision model and cross-encoder

Both model types read the query and the document together. They differ in
four ways.

- **Attention.** BERT uses "bidirectional self-attention" [13]. Generative
  models use causal attention. RankLLaMA describes it: "the model's attention
  mechanism only considers the preceding elements in the input sequence" [12].
  So in a generative model, only the last tokens see the whole query and the
  whole document (inference from [12]).
- **Source of the score.** The cross-encoder reads the `[CLS]` vector with "a
  single layer neural network" [14]. A generative model gives the probability
  of a token or writes text ("From a question to a score"). The decision
  models in [4] return probabilities without writing text.
- **Training.** The authors of the cross-encoder in
  `research/cross-encoder-reranking.md` trained it only on relevance labels
  from MS MARCO. A zero-shot generative model has no training on relevance
  labels. It follows the instruction in the prompt [8][3]. This research did
  not find what data trained the decision models in [4].
- **Size.** In [4], the decision models are Jev, Clef-flash
  with 9B parameters and pplx-decider with 27B parameters. The strongest
  cross-encoder in [4] is monoT5-3B. The cross-encoder of this project,
  MiniLM-L6, is much smaller (inference). This research did not find the
  size of Jev.

**Results on SciFact.** Two sources rerank the BM25 top 100 on SciFact. Their
setups differ: [4] cuts each candidate to 256 tokens, and monoT5-3B scores
0.766 in [8] and 0.757 in [4]. The table gives nDCG@10.

| Model | Type | Sun et al. 2023 (RankGPT) [8] | Zhuang et al. 2026 [4] |
|---|---|---|---|
| BM25 alone | first stage | 0.679 | not in its Table 2 |
| MiniLM-L6 | cross-encoder | not tested | 0.681 |
| monoT5-3B | cross-encoder | 0.766 | 0.757 |
| gpt-3.5-turbo, listwise | generative | 0.704 | not tested |
| GPT-4, listwise, top 30 only | generative | 0.750 | not tested |
| Jev, three levels | decision model | not tested | 0.786 |
| pplx-decider 27B, three levels | decision model | not tested | 0.801 |

RankGPT reports percentages, which this table shows as fractions. In [4],
every model read the same text, cut to "the first 256 FLAN-UL2 tokens" [4].

FLAN-UL2 is an open generative model that [4] uses as a baseline. Over eight
BEIR sets, "Jev and the 27B pplx-decider rerank ahead of FLAN-UL2 and three
cross-encoders on average" [4]. On the eight-set mean, the lead of Jev over
monoT5-3B is small (0.014) [4]. The lead holds on four of the eight sets [4].
On SciFact, the lead is 0.029 (computed). On SciFact, both decision models
score above the two cross-encoders in the table [4].

The results of [4] come from one setup of one research group. Its 256-token
cut is shorter than the 512-token input limit of the cross-encoder of this
project (inference). Abdallah et al. found that rerankers that use a generative
model are better "on familiar queries" [27]. On novel queries, from a new
dataset of "queries unseen by pretrained models", their gain varies [27]. So a
SciFact result can overstate the gain of such a reranker on other data
(inference).

Rank1 reports SciFact in another setup. Its first stage is BM25S, another
BM25 implementation. There, Rank1-7B scores 0.772 nDCG@10 and monoT5-3B 0.761
[20]. These numbers are not comparable with the table.

**Results on TREC DL.** Gruber 2026 reranks the BM25 top 100 (Pyserini,
k1 = 0.9, b = 0.4) with passages cut to 512 tokens [29]. The table gives
nDCG@10 from its Table 14. The pooled column weights the two years by their
query counts, 43 and 54 (computed).

| System | DL 2019 | DL 2020 | Pooled |
|---|---|---|---|
| BM25 alone | 0.506 | 0.480 | 0.492 |
| bge-reranker-v2-m3 | 0.724 | 0.681 | 0.700 |
| Jev 1.14, one request per passage (layout C) | 0.728 | 0.691 | 0.707 |
| Cohere Rerank 4 Pro | 0.749 | 0.709 | 0.727 |

- Jev 1.14 costs $1.67 per 1,000 queries at list price (Table 2 of [29]).
- Cohere Rerank 5 was listed on OpenRouter, "but they were not tested"
  [29].
- In the same paper, the decision model Microsoft Decision 1 scores 0.771
  and 0.761 [29].

**Calibration.** Jev's vendor promises calibrated probabilities [4]. Zhuang
et al. 2026 found them overconfident: "of the DL21 pairs it scores above 0.9,
only 66% are relevant" [4]. A fit with two parameters on DL19 "removes much of
it and transfers to DL21" [4]. Zhuang et al. 2026 also found that "no model we
test, including Jev, produces native probabilities that are calibrated against
TREC assessors" [4]. For ranking, calibration does not matter, because only
the order counts (inference).

## Long candidates

**Context windows.** The OpenRouter catalog lists 48 decision models [15].
Three of them list a context window of 0. For the other 45, the context
window is from 8,192 to 1,050,000 tokens, with a median of 131,072 tokens
(computed from [15]). The cross-encoder of this project reads at most 512
tokens (`research/cross-encoder-reranking.md`). The longest SciFact document
has 1,937 BERT tokens. So it fits in each of the 45 models with a listed
context window. Another tokenizer can need more tokens, but 8,192 is more than
four times 1,937 (inference).

**Pointwise.** In pointwise scoring, one model run holds one query and one
candidate. If the candidate fits in the context window, the decision model
reads it whole (inference). A long candidate costs more input tokens
(inference).

**Listwise.** In listwise scoring, one prompt holds 20 candidates. RankGPT
cuts each candidate to its first 300 words before it builds the prompt. This
is in its code, `max_length = 300`, not in the paper [8].

Liu et al. 2023 found that "performance is highest when relevant information
occurs at the beginning or end of its input context", a "U-shaped performance
curve" [16]. Their test was question answering, not ranking [16]. The U-shape
does not always hold. Its high start, the primacy bias, weakens when the input
fills more than half of the context window [25]. In realistic RAG, the
position bias "is actually marginal" [26]. In listwise reranking, the bias is
against the end of the input [24]. So a long listwise prompt can lose a
relevant candidate, and its position matters (inference).

**Input past the context window.** OpenRouter documents two results for a
generative request that is too long. Without context compression, "the
request will fail with an error message suggesting you either reduce the
length or enable context compression" [17]. With it, OpenRouter removes or
cuts messages "from the middle of the prompt, until the prompt fits within the
model's context window" [17]. Endpoints with "8k (8,192 tokens) or less
context length" use compression by default [17]. The page does not mention
the decisions endpoint. So this research did not verify what a decisions
request past the context window does.

**Compared with the cross-encoder.** The cross-encoder cuts the end of a long
document without a warning (`research/cross-encoder-reranking.md`). A
pointwise decision model reads the whole SciFact document (inference). The
published SciFact results in [4] cut all models to 256 tokens. So no source in
this note shows what the full text adds for a decision model on SciFact.

## Open questions

### For #5 (Define the MVP)

- **Layout A is pointwise.** One question for each candidate gives 100
  independent scores (inference). Layout B can be listwise only with a
  generative model, because the endpoint returns no permutation ("Pointwise
  and listwise scoring").
- **The `score` question gives expected relevance.** With FLAN-UL2, three
  levels beat yes/no on average [3]. In the reproduction of Zhuang et al. 2026,
  "the gain comes mostly from SciFact" [4]. #5 decides which question type to
  use ("From a question to a score").
- **Decision models led on SciFact in one study.** Jev and pplx-decider scored
  0.786 and 0.801 nDCG@10, and MiniLM-L6 scored 0.681 [4]. The MVP can test
  whether this holds with full document text.
- **Ties.** Decision-model scores can tie. In [4], "ties keep the BM25
  order". The run must fix a tie rule.
- **Probabilities are not calibrated.** Compare rankings, not raw
  probabilities [4].
- **Reasoning rerankers.** Rank1 or Rank-R1, two reasoning rerankers, could
  be a fourth reranker next to the three rerankers of #5 [20][21].

### Other open questions

- This research did not find how a decision model computes its
  probabilities. No public page states it [5][7].
- The docs do not define the `confidence` value of an answer [5].
- This research did not verify what a decisions request past the context
  window does [17].
- This research did not find what data trained the decision models in [4].
- This research did not find why RankGPT counts 10 requests for 100
  candidates, and not 9 [8].
- This research found no test of listwise scoring with a generative model of
  7B parameters or fewer that has no training for ranking. The searches were
  on arXiv, for RankZephyr, FIRST, Rank-R1, ReasonRank, and zero-shot listwise
  scoring with small models.
- No source confirms that the decisions endpoint makes one model run for each
  question. Layout A is pointwise only if it does.

## Sources

1. https://arxiv.org/abs/2003.06713 (read at https://ar5iv.labs.arxiv.org/html/2003.06713): R. Nogueira, Z. Jiang, J. Lin, "Document Ranking with a Pretrained Sequence-to-Sequence Model", 2020. Abstract and Section 2 (input template, "true" and "false" logits).
2. https://arxiv.org/html/2204.07496: D. Sachan et al., "Improving Passage Retrieval with Zero-Shot Question Generation" (UPR), 2022. Abstract.
3. https://arxiv.org/html/2310.14122: H. Zhuang et al., "Beyond Yes and No: Improving Zero-Shot LLM Rankers via Scoring Fine-Grained Relevance Labels", 2023. Section 3 (labels, expected relevance), results table (RG-3L 0.4992), Section 5 (ties), Limitations (log-probabilities).
4. https://arxiv.org/html/2611.11480: S. Zhuang, X. Ma, M. Petri, J. Lin, "Beyond Ranking: Are Decision Models Calibrated Relevance Scorers?", 2026. Abstract, Section 2, Section 3.1 (BM25 top 100, 256-token cut), Section 3.2 (Jev through OpenRouter), Table 2 (nDCG@10, ties), Section 5 (calibration).
5. https://openrouter.ai/docs/client-sdks/python/sdks/decisions/README.md and https://openrouter.ai/docs/client-sdks/python/components/decisionsnoulanswer.md : OpenRouter decisions endpoint and answer fields.
6. https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request.md : API reference, `score` example (probabilities 0, 0.01, 0.99; score 1.99).
7. https://openrouter.ai/docs/guides/community/jev.md : Jev guide on OpenRouter, table of question types and answers.
8. https://arxiv.org/html/2304.09542v3: W. Sun et al., "Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents" (RankGPT), 2023. Sections 3.1 and 3.2 (permutation, sliding window), Section 4 (latency), Section 6.1 (window 20, step 10), Section 6.5 (start order), Table 1 (nDCG@10), Appendix F (missing passages), Table 11 (cost). Code: https://github.com/sunnweiwei/RankGPT, `rank_gpt.py`, main branch on 2026-12-08 (`max_length = 300`).
9. https://arxiv.org/html/2306.17563: Z. Qin et al., "Large Language Models are Effective Text Rankers with Pairwise Ranking Prompting" (PRP), 2023. Introduction ("more than 50%"), Section 2.1 (calibration, generation API), Section 2.2 (failure patterns), Section 3 (O(N²)), results ("moderate LLMs").
10. https://arxiv.org/html/2310.07712: R. Tang et al., "Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in Large Language Models", 2023. Introduction.
11. https://arxiv.org/html/2309.15088: R. Pradeep, S. Sharifymoghaddam, J. Lin, "RankVicuna: Zero-Shot Listwise Document Reranking with Open-Source Large Language Models", 2023. Training data ("about 12%").
12. https://arxiv.org/html/2310.08319: X. Ma et al., "Fine-Tuning LLaMA for Multi-Stage Text Retrieval" (RankLLaMA), 2023. Method (uni-directional attention).
13. https://arxiv.org/html/1810.04805: J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 2018. Section 3.
14. https://arxiv.org/html/1901.04085: R. Nogueira, K. Cho, "Passage Re-ranking with BERT", 2019. Section 2 ("single layer neural network").
15. https://openrouter.ai/api/v1/models?output_modalities=decisions : OpenRouter catalog of decision models, `context_length` fields, read on 2026-12-08. https://openrouter.ai/api/v1/models : full catalog, entry `qwen/qwen4-35b-a3b` ("an open-weight multimodal model", created 2026-12-04), read on 2026-12-08.
16. https://arxiv.org/html/2307.03172: N. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts", 2023. Section 2.3 and Figure 1.
17. https://openrouter.ai/docs/guides/features/message-transforms.md : OpenRouter context compression.
18. https://arxiv.org/abs/2310.09497: S. Zhuang, H. Zhuang, B. Koopman, G. Zuccon, "A Setwise Approach for Effective and Highly Efficient Zero-shot Ranking with Large Language Models", SIGIR 2024. Abstract.
19. https://arxiv.org/abs/2406.15657: R. G. Reddy et al., "FIRST: Faster Improved Listwise Reranking with Single Token Decoding", 2024. Abstract; https://arxiv.org/html/2406.15657v1 (Zephyr β, "a 7B LLM").
20. https://arxiv.org/html/2502.18418v2: O. Weller et al., "Rank1: Test-Time Compute for Reranking in Information Retrieval", 2025. Abstract, Section 3.1 (pointwise baselines), Table 6 (BEIR, SciFact column), Appendix F (last "true" or "false" token).
21. https://arxiv.org/abs/2503.06034: S. Zhuang, X. Ma, B. Koopman, J. Lin, G. Zuccon, "Rank-R1: Enhancing Reasoning in LLM-based Document Rerankers via Reinforcement Learning", 2025. Abstract.
22. https://arxiv.org/html/2505.19334: C. Godfrey et al., "Likert or Not: LLM Absolute Relevance Judgments on Fine-Grained Ordinal Scales", 2025. Abstract, design requirement D2 (no token probabilities), comparison with Zhuang et al. 2023 (mode, not mean).
23. https://arxiv.org/html/2312.02724v1: R. Pradeep, S. Sharifymoghaddam, J. Lin, "RankZephyr: Effective and Robust Zero-Shot Listwise Reranking is a Breeze!", 2023. Introduction ("only 7B parameters"), shuffled-input results, Table 3 (malformed outputs).
24. https://arxiv.org/abs/2604.03642: J. Qiao et al., "LLM-based Listwise Reranking under the Effect of Positional Bias", 2026. Abstract.
25. https://arxiv.org/abs/2508.07479: B. Veseli, J. Chibane, M. Toneva, A. Koller, "Positional Biases Shift as Inputs Approach Context Window Limits", 2025. Abstract.
26. https://arxiv.org/abs/2505.15561: F. Cuconasu et al., "Do RAG Systems Really Suffer From Positional Bias?", 2025. Abstract.
27. https://arxiv.org/abs/2508.16757: A. Abdallah et al., "How Good are LLM-based Rerankers? An Empirical Analysis of State-of-the-Art Reranking Models", 2025. Abstract.
28. https://arxiv.org/abs/2606.01782: H. Li, C. Yu, B. Koopman, G. Zuccon, "More Efficient LLM Reranking with Whole-Pool, Setwise, Long-Context Language Models", 2026. Abstract.
29. https://arxiv.org/abs/2611.35121: J. Gruber, "Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost", 2026. Table 2 (systems, cost), Table 14 (nDCG@10 per set), Section 8.
