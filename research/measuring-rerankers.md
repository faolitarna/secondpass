# Measuring rerankers

Issue #2 (Research: evaluation). This note lists the facts and options for
measuring search quality, the ceiling of the first stage, latency, cost and
significance, with QVHighlights in its own section. Status: draft, not yet
reviewed by the owner; the metrics are chosen in #5 (Define the MVP).

Numbers in brackets, such as [3], point to the Sources section. "Computed"
marks a number that this research computed from the data files. "Inference"
marks a conclusion that no source states.

## Terms

- **BM25**: a ranking function that scores a document by the query words it
  contains. Rare words and repeated matches score higher.
- **First stage**: the search that selects the candidates. Here it is BM25.
- **Reranker**: a model that gives each candidate a new score for the query.
- **Grade**: the integer label of a query–document pair, for example 0–3.
- **Saliency grade**: in QVHighlights, an annotator's 0–4 rating of how
  well one relevant 2-s clip matches the query.
- **Gain**: the value that a graded metric gives to one document. Most tools
  use the grade as the gain.
- **Pool**: the documents that annotators judged for one query. A pool is
  usually the union of the top results of many systems.
- **Hole**: an unjudged document in the top k of a run.
- **Run**: the ranked list of documents that one system returns for each
  query.
- **Qrels**: the file of labels. It holds one line per judged query–document
  pair, with an integer grade.
- **Cutoff (@k)**: the metric looks only at the top k documents of the run.
- **Relevance threshold**: the lowest grade that a binary metric counts as
  relevant.
- **Judged document**: a document that has a line in the qrels, relevant or
  not. An **unjudged document** has no line.
- **Candidate set**: the top k documents of the first stage for one query.
  This note uses k = 100 unless it states another value.
- **Oracle reranking**: a reordering of the candidate set by the true labels,
  highest grade first. It is the best ranking that a reranker can produce.
- **Per-query score**: the value of a metric for one query. A reported metric
  is the mean of the per-query scores.
- **Arm**: one reranker setting that an experiment compares (see AGENTS.md).

## Quality metrics

All metrics below are computed per query and then averaged over the queries.

| Metric | What it shows | Label type | Relevant per query | Fits |
|---|---|---|---|---|
| nDCG@k | Gain of the top k, discounted by rank, divided by the gain of the ideal ranking | graded or binary | one or many | all text datasets; QVHighlights, with the saliency grade as the grade (see QVHighlights) |
| MRR@k (RR) | 1 / rank of the first relevant document; 0 if none in the top k | binary | built for one | caption datasets, SciFact, ArguAna, FiQA |
| Recall@k | Share of all relevant documents that are in the top k | binary | many | all; Recall@100 measures the first stage |
| Success@k (named R@k in video papers; not Recall@k) | 1 if any relevant document is in the top k, else 0 | binary | one | caption datasets |
| Precision@k | Share of the top k that is relevant | binary | many | TREC DL, TREC-COVID, NFCorpus, Touché |
| MAP (AP) | Mean of the precision at each rank that holds a relevant document. Not the QVHighlights mAP, which uses time overlap (see QVHighlights) | binary | many | TREC DL, TREC-COVID, NFCorpus |
| R-Precision | Precision at rank R, where R is the number of relevant documents | binary | many | TREC DL, TREC-COVID |
| NCG@k | Gain of the top k without a rank discount, divided by the ideal gain | graded | many | the candidate set of any graded dataset |
| Judged@k | Share of the top k that has a label | none | any | all; a check, not a quality metric |

Sources for the definitions: ir_measures [1], trec_eval [4], BEIR [3],
TREC DL 2019 [2], Rosset et al. for NCG [10].

**Notes on the metrics.**

- BEIR chose nDCG@10 as its only main metric. Its reason: nDCG works for
  binary and graded labels. BEIR rejects precision and recall as main metrics
  because they ignore rank. It rejects MRR and MAP because they cannot use
  graded labels [3].
- TREC DL 2019 uses nDCG@10 as its main metric. It "makes use of our 4-level
  judgments and focuses on the first results that users will see" [2].
- TREC DL passages: binary metrics count only grade 2 and 3 as relevant [2].
  candidate-datasets.md gives both counts. So the TREC DL convention for
  MAP, MRR and Recall on passages is relevance threshold 2.
- trec_eval uses relevance threshold 1 by default. Its flag `-l` changes it.
  The ir_measures parameter `rel` does the same [1, 4].
- trec_eval's nDCG follows Järvelin and Kekäläinen [4, 5]. The gain of
  nDCG differs between tools. trec_eval uses the grade as the gain by
  default; a command-line parameter overrides it [4]. Some papers use
  an exponential gain. So two nDCG values are comparable only if both use
  the same gain (inference).
- trec_eval skips a query that has relevant documents but no retrieved
  documents, unless you give the flag `-c` [4].
- MS MARCO's official passage metric is MRR@10 (the script sets
  `MaxMRRRank = 10`) [6]. Text–video papers report R@1, R@5, R@10, median
  rank and mean rank [7].
- With exactly one relevant document per query, several metrics collapse.
  MRR equals MAP. nDCG@k equals 1 / log2(rank + 1). Recall@k equals
  Success@k. (Inference, from the definitions.)
- The ECCV Caption paper found many missing labels in single-label caption
  benchmarks. Under its corrected labels and the metric mAP@R, the system
  ranking changes compared to R@K [8].
- Whether a mean of RR values is valid is debated: one position says RR is
  not an interval scale [9]. This note did not read that debate at its
  primary source (see Open questions).

## Ceiling of the first stage

A reranker only reorders the candidate set. It cannot add a relevant
document that BM25 did not return. So the first stage sets an upper bound on
quality after reranking.

**Measures of the ceiling.**

- **Recall@100 of BM25.** The share of relevant documents that are in the
  candidate set. It is binary. BEIR reports Recall@100 next to nDCG@10 in an
  appendix table [3].
- **NCG@100 of BM25.** Rosset et al. define NCG as the cumulative gain of an
  unordered candidate set, divided by the ideal cumulative gain. It is nDCG
  without the rank discount [10]. TREC DL 2019 reports NCG@100 (documents)
  and NCG@1000 (passages) for the same reason: it tells how much of the
  graded gain the candidates hold [2].
- **Oracle nDCG@10.** The nDCG@10 of the oracle reranking of the candidate
  set. It is the highest nDCG@10 any reranker can reach on that set.

**Reported numbers.** On TREC DL 2019 passages, JointRank reports nDCG@10
50.58 for BM25 and 89.22 for the oracle of the BM25 top 100 [11]. Balog et
al. report the same pair, 0.506 and 0.892, but this note did not confirm
that their candidate set is the top 100 [12] (see Open questions). On eight
BEIR datasets, the oracle of the BM25 top 100 averages 79.15 nDCG@10. BM25
averages 43.60. On NFCorpus the oracle reaches only 54.39 [11].

**How papers report reranker gain.**

1. Run BM25 and the reranker on the same candidates. Report both nDCG@10
   values. BEIR does this for BM25 + cross-encoder on the BM25 top 100 [3].
2. Report the oracle row next to them [11, 12].
3. Report a candidate-set measure (NCG@k or Recall@k) next to the main metric.
   TREC DL 2019 does this, and found that runs with better candidate sets did
   not always reach a better nDCG@10 [2].

**Options for a relative measure (inference).** None of the sources above
defines one. Two candidates:

- The gain over BM25 divided by the gap from BM25 to the oracle: the share of
  the headroom that the reranker closes.
- The reranker's nDCG@10 divided by the oracle nDCG@10.

**Notes.**

- Recall@100 and the oracle nDCG@10 can disagree. The oracle nDCG@10
  depends only on the best ten candidates. Recall@100 counts all relevant
  documents. (Inference, from the definitions.)
- TREC DL gives a fixed candidate set for its rerank subtask. The documents
  task gives 100 candidates, the passages task 1,000 [2]. A project that runs
  its own BM25 gets a different candidate set.

## Latency and cost

This section describes the method only. Prices belong to #3 (Research:
stack).

### Latency per stage

**Facts.**

- Santhanam et al. argue that IR benchmarks should report "a query latency
  and the corresponding cost budget for a reproducible hardware setting"
  next to quality. The best system changed with how efficiency was weighted
  [13].
- Hofstätter and Hanbury propose two timing setups. A full-system benchmark
  answers one query at a time and measures latency and throughput. A
  reranking benchmark gives the reranker a fixed candidate list and times it
  alone. They ask for runs on the same hardware, repeated several times [14].
- The PyTorch benchmark guide says to run a warm-up before timing. The first
  call includes library load time. On a GPU, a timer without CUDA
  synchronization measures only the kernel launch. The thread count changes
  which version is faster [15].

**Method (inference, assembled from the facts above).**

1. Time each stage of each query on its own: BM25 retrieval, the fetch of
   the candidate texts, and the reranker call.
2. Record the time of every query, not only the mean.
3. Report the median (p50) and the 95th percentile (p95).
4. Keep the warm-up calls out of the per-query times.
5. Report the warm-up time as the cold-start time.
6. Record the batch size of a local model.
7. For an API, record whether one request carries all 100 candidates or
   one request carries one pair.
8. Record the hardware and the thread count.
9. For an API, record the time of day of the run.

Notes on the method:

- A mean hides slow outliers. The percentiles show them.
- For a local model, cold start includes the model load. For an API, it can
  include a new connection.
- A local cross-encoder scores the 100 pairs of one query in batches.
  Per-query latency and throughput change with the batch size.
- Network time is part of the API latency.

### Cost per query

One query sends about 100 query–document pairs to the reranker. The cost
unit decides how the 100 pairs map to cost.

| Unit | What one query costs | Source |
|---|---|---|
| Search unit | One query with up to 100 documents is one search unit. A long document is split into chunks (see the first note below). | [16] |
| Tokens (rerank API) | Query tokens × number of documents + the tokens of all documents | [17] |
| Per search or per token, by model | The OpenRouter model page states the unit for each rerank model and provider | [18] |
| Input tokens (decision endpoint) | Billed on input tokens; output tokens are not billed. One request holds one `state` and a map of questions. | [19] |
| GPU or CPU time (local model) | One forward pass per pair, so 100 passes per query | inference |

**Notes (inference).**

- A document over 500 tokens, query included, is split into chunks. Each
  chunk counts as one document [16].
- With a search unit, the top 100 fits one unit only if no candidate is
  split. Long documents, such as TREC-COVID abstracts or ArguAna arguments,
  can push a query over 100 chunks.
- With token pricing, the query is counted once per document. A long query,
  such as an ArguAna argument of about 193 words (candidate-datasets.md), costs about
  100 times its length.
- The decision endpoint can carry 100 candidates as 100 questions in one request,
  or as separate requests. The token count, and so the cost, differs between
  the two layouts.
- The cost of one run is about (test queries × cost per query). candidate-datasets.md
  gives the query counts.

## Significance with few queries

TREC DL 2019 has 43 test queries and TREC DL 2020 has 54 (candidate-datasets.md).

**Facts.**

- A paired test compares two arms on the same queries. Its input is the two
  lists of per-query scores.
- Smucker, Allan and Carterette compared five paired tests on TREC runs. The
  t-test, the bootstrap and the randomization (permutation) test largely
  agree. The Wilcoxon and sign tests disagree with them, and the authors say
  their use should be discontinued [20].
- A Type I error is a test that finds a difference where none exists. A
  Type III error is a test that finds a real difference but in the wrong
  direction.
- Urbano, Lima and Hanjalic simulated 25, 50 and 100 topics. The t-test and
  the permutation test keep the Type I error rate at the α level. They
  recommend the t-test first. The permutation test can use other test
  statistics. The bootstrap-shift test is biased towards small p-values [21].
- The same study found Type III error rates of up to 2%. The highest rates
  occur with the metrics P@10 and RR. They also occur with small topic sets
  [21].
- ranx `compare()` offers a paired t-test, Fisher's randomization test and
  Tukey's HSD test. The default in the code is the t-test, with a p-value
  threshold of 0.01. Its docstring says the randomization test is the
  default, which conflicts with the code [22].
- pytrec_eval's example runs `scipy.stats.ttest_rel` on per-query scores [23].
- TREC DL 2019 compares runs as vectors of 43 per-query nDCG@10 scores [2].

**Per-query comparison (inference).** Count, per pair of arms, the queries
where one arm wins, ties or loses. With 43 queries, a few queries can decide
a mean difference. A list of the largest per-query changes shows which
queries do so.

**Multiple arms (inference).** Three arms give three pairwise comparisons.
Each test at α = 0.05 adds its own chance of a false positive. Tukey's HSD
test [22] compares all pairs together.

**Relevance per test set (inference).** The number of test queries decides
how much this section matters. The query counts come from candidate-datasets.md.

| Test queries | Datasets | Consequence |
|---|---|---|
| About 50 | TREC DL 2019 (43), Touché-2020 (49), TREC-COVID (50), TREC DL 2020 (54) | A significance test is needed. A few queries can decide a mean difference. |
| 300 to 650 | SciFact (300), NFCorpus (323), FiQA-2018 (648) | A test is still useful. Small differences can still be noise. |
| Over 1,000 | ArguAna (1,406), QVHighlights (1,542 test, 1,550 val), the caption datasets | Small differences are likely to be significant. The size of a difference and the per-query comparison then say more than the p-value. |

## Unjudged documents

A reranker can move documents into the top 10 that no annotator saw. Most
tools score them as not relevant.

**Facts.**

- trec_eval marks a document missing from the qrels as -1. Most measures
  treat -1 like grade 0 [4].
- Judged@k is the share of the top k that has a label [1]. BEIR reports the
  share of holes in the top 10 as Hole@10. BM25 had 6.4% holes in its top 10, TAS-B (a dense model)
  31.8% [3].
- After BEIR judged 980 more pairs on TREC-COVID, one dense model rose from
  0.654 to 0.735 nDCG@10 [3].
- On Touché 2020, many results of neural models are unjudged. After
  post-hoc judgments and the removal of short passages, neural models gained
  up to 0.52 nDCG@10. BM25 stayed the best [27].
- **Condensed lists** remove unjudged documents from the run, then compute
  the metric. The method comes from Sakai (2007) [26]. trec_eval does this
  with `-J` and warns: "DO NOT USE, unless you really know what you're
  doing" [4]. ir_measures offers it as `judged_only` for nDCG, AP, P and
  other measures [1].
- Fröbe et al. found that condensed lists often overestimate effectiveness.
  Treating unjudged documents as all non-relevant or all relevant gives loose
  bounds. They propose bootstrapped nDCG with sampled labels for the holes
  [25].
- Bpref and infAP are designed for incomplete labels. Bpref compares judged
  relevant and judged non-relevant documents and ignores unjudged ones [1].
- MacAvaney and Soldaini fill holes with model-predicted labels, from one
  known relevant document per query. The predictions often disagree with
  people, but the system ranking reaches a correlation over 0.86 with full
  labels [24].

**Options for handling holes.**

| Option | Trade-off |
|---|---|
| Treat as not relevant (default) | Simple; underrates a reranker that finds new relevant documents |
| Condensed list (`judged_only`) | Removes the penalty; often overestimates [25] |
| Report Judged@10 next to nDCG@10 | Shows the risk; does not correct it |
| Judge the holes by hand | Exact for the holes judged; costs time and differs from the original judges |
| Predicted labels for holes | Cheap; labels are noisy [24] |

**Notes (inference).**

- TREC DL was judged from pools of many systems [2]. This note did not
  check how TREC-COVID was judged. Where a pool includes BM25 runs, BM25
  candidates are often judged. The caption datasets label only
  the item's own clip, so every other document is unjudged and counted as
  not relevant.
- A reranker that is better at meaning than at word overlap is the most
  likely to surface holes. So holes can bias a comparison of rerankers, not
  only BM25 against a reranker.

## QVHighlights

QVHighlights (candidate-datasets.md) has graded labels inside the relevant windows.
Its segments have no text. Text must be generated for each segment before
BM25 can index it.

Terms for this section:

- **Video**: one 150-s piece of a source video. QVHighlights calls it a
  video, with an id `vid` [28, 29].
- **Segment**: a piece of a video that the search returns as a document.
- **2-s clip**: the dataset's annotation unit, a segment of 2 s.
- **Window**: a labelled relevant time range, made of consecutive 2-s clips.
- **Annotator**: a person who labelled the data. The paper calls them
  workers.
- **Saliency grade**: see Terms. Each relevant clip has three.
- **IoU**: intersection over union of two time ranges.

### Dataset facts

- The videos come from vlogs and news on YouTube. Source videos of 5–30
  minutes were cut into 150-s videos [28].
- One annotator wrote a query for a video and then selected all relevant
  2-s clips. A query can have several disjoint windows.
- In a check of 600 query–video pairs, three annotators each marked windows.
  About 90% of the queries had a mean IoU above 0.9 [28].
- Three other annotators gave each relevant clip a saliency grade from 0
  (Very Bad) to 4 (Very Good) [28, 29].
- Splits: train 7,218, val 1,550 and test 1,542 queries (computed).
- Test has 1,529 distinct videos. They hold 114,340 2-s clips, counted once
  per video (computed).
- The test labels are public. The release file `highlight_test_release.jsonl`
  has no labels. The evaluation server has shut down, and the author released
  `highlight_test_with_gt.jsonl` with the labels [30]. Its commit date is
  2026-03-09 [34].
- Label fields per jsonl line: `qid`, `query`, `vid`, `duration`,
  `relevant_windows` (list of [start, end] in seconds), `relevant_clip_ids`
  (index of each relevant 2-s clip, from 0) and `saliency_scores` (three
  grades per relevant clip) [29].
- The annotations are under CC BY-NC-SA 4.0. The code is under MIT [29].
- `subs_train.jsonl` holds subtitle lines with time ranges for train videos
  only [29].

Test-split numbers (computed):

| Measure | Value |
|---|---|
| Windows per query | 1.79 (1,031 queries have one window) |
| Relevant 2-s clips per query | 21.3 (min 6, max 75) |
| Share of a video inside its windows | 28.5% |
| Window length | mean 23.8 s, median 16 s; 39% are 10 s or shorter |
| Videos with a duration of 150 s | 96.9% |
| Source videos | 476 YouTube ids for 1,529 videos |
| Videos per query | 1,542 queries on 1,529 videos |

All windows start and end on a 2-s boundary (computed on val).

### Official metrics

The official script is `standalone_eval/eval.py` [31, 32]. It has two
tasks: moment retrieval (MR) and highlight detection (HL). Both work inside
the query's own video.

- **R1@IoU 0.5 and 0.7 (MR).** Take the top predicted window. Find the
  window with the highest IoU with it. R1@0.7 is the share of
  queries where that IoU is 0.7 or more [31].
- **mAP over IoU thresholds (MR).** Detection-style average precision over
  the top 10 predicted windows. It is not the MAP of the Quality metrics
  section. A predicted window is a hit when its IoU with an unmatched
  window reaches the threshold. The script
  averages AP over the thresholds 0.5, 0.55 … 0.95. It also reports
  mAP@0.5, mAP@0.75, and mAP for short (≤ 10 s), middle (10–30 s) and long
  (> 30 s) windows [28, 31, 33].
- **HL-mAP.** The system gives a score to every 2-s clip of the video. A clip
  is positive when its saliency grade reaches a minimum: Fair (2), Good (3) or Very
  Good (4). AP is computed per annotator and averaged. The paper's headline
  uses Very Good [28, 31].
- **HIT@1.** Whether the top-scored clip is positive. The paper says it
  averages over the three annotators [28]. The code takes the maximum over
  the three annotators [31].

### Retrieval framings

Each framing turns QVHighlights into ranked retrieval of text-described
segments. Each lists what counts as relevant and which metrics apply.

**Framing A: search within one video, 2-s clips as documents.**

- Relevant: a clip in `relevant_clip_ids`.
- Grade options: the mean of the three saliency grades, rounded; or one qrels file per
  annotator, with the metric averaged, as the official HL-mAP does.
  trec_eval reads grades as integers [4], so a mean needs rounding or
  scaling.
- Metrics: nDCG@k with the saliency grade as the grade; AP or P@k with a
  threshold.
  HL-mAP and HIT@1 are this framing with a binary threshold.
- Trade-off: matches the official labels exactly. A 2-s clip carries little
  text. A video has at most 75 clips, so all clips can fit in the top 100.

**Framing B: search within one video, fixed-length segments (for example
10 s).**

- Relevant: options are any overlap with a window; IoU at or above a
  threshold; or a share of the segment inside a window.
- Grade: the maximum or the mean saliency grade of the 2-s clips inside.
- Metrics: nDCG@k, AP, P@k, MRR.
- Trade-off: more text per segment. The relevance rule changes the labels.
- On test, counted per query, there are 23,082 10-s segments. 8,172 of
  them overlap a window, and 3,218 of those only partly (computed).

**Framing C: search across the corpus, 2-s clips or fixed segments.**

- Relevant: as in A or B, but only inside the query's own video. Every
  segment of every other video counts as not relevant.
- Metrics: nDCG@k, Recall@k, MRR, Success@k.
- Trade-off: a real first stage. The test index holds 114,340 2-s clips or
  22,887 10-s segments, each counted once per video (computed). Most queries match many segments in other videos that nobody
  judged (see Pitfalls).

**Framing D: windows as documents.**

- Relevant: the query's own windows. Every other query's window counts as
  not relevant.
- Metrics: MRR, Success@k, Recall@k; nDCG with the mean saliency grade of
  the window as the grade.
- Trade-off: close to the caption datasets, with about 1.8 relevant per
  query. The document boundaries come from the labels, so the corpus holds
  only the parts that some query asked about (inference).

### BM25 ceiling per framing

1. Build the qrels for the framing: one line per relevant segment, with its
   grade.
2. Run BM25 on the generated segment text and keep the top 100 per query.
3. Compute Recall@100 with a relevance threshold, and NCG@100 with the
   grades, using the same qrels.
4. Compute the oracle nDCG@10: sort the candidates by grade and score them.

No framing has a ceiling value yet. The segments have no text, so BM25
cannot run. The numbers below come from the labels only.

**Notes per framing (computed or inference).**

- In framing A, a video has at most 75 clips (computed). BM25 returns only
  clips that share a word with the query. A 2-s clip has little text, so
  BM25 can miss relevant clips, and Recall@100 can be below 1.
- If the reranker scores every clip of the video instead of the BM25
  results, BM25 sets no ceiling (inference).
- Framing B behaves the same: a 150-s video has 15 10-s segments.
- In framing C, Recall@100 measures a real ceiling, but only against the
  labels of the query's own video.
- In framing D, the corpus is the 2,761 test windows (computed), and
  Recall@100 behaves as in the caption datasets.

### Pitfalls

- **Partial overlaps.** A fixed segment can hold a window edge. The
  relevance rule decides whether it counts. 3,218 of 8,172 overlapping 10-s
  test segments are partial (computed).
- **Grade 0 means two things.** Inside a window, 0 is "Very Bad" from an
  annotator. Outside a window, the official script also fills 0 [31]. A
  qrels file must keep these apart, or leave clips outside windows
  unlabelled.
- **Queries without a positive clip.** At the Very Good threshold, 1,359 of
  4,626 query–annotator pairs have no positive clip (computed). The official
  AP returns 0 for such a pair [33], so HL-mAP cannot reach 100.
- **Near-duplicate segments.** Each source video gives about three 150-s
  videos (computed: 476 sources for 1,529 test videos). In framing C, the
  other videos of the same source can show the same scene, with no label.
  Neighbouring segments of one video can also look alike.
- **Few annotators.** One annotator selected the windows of a query [28].
  Three annotators gave saliency grades. On test, the three saliency grades
  of a clip differ by two or more levels for 47% of clips. All three agree
  on 10.5% (computed).
- **Mean versus maximum over annotators.** The paper and the code differ for
  HIT@1 [28, 31]. A metric built on saliency must state which it uses.
- **Generated text.** Results depend on how the segment text was generated.
  candidate-datasets.md notes the same for generated queries in sport data.

## Tools

Facts only; the tool is chosen in #3 (Research: stack).

- **trec_eval**: the reference C tool of TREC. It reads qrels and runs in
  TREC format [4].
- **pytrec_eval**: a Python interface to trec_eval [23].
- **ir_measures**: one interface over several providers, including
  pytrec_eval, ranx and its own `judged` provider. It lists which provider
  computes each measure [1].
- **ranx**: computes metrics and statistical tests, and compares runs in one
  call [22].
- **QVHighlights `eval.py`**: computes the official MR and HL metrics from a
  jsonl prediction file [31].

## Open questions

### Answers for candidate-datasets.md

candidate-datasets.md asked: when a query has only one known relevant document, how
much does that distort a comparison of rerankers?

- The metrics lose resolution. MRR, MAP and nDCG then measure only the rank
  of one document (inference, from the definitions).
- Similar documents count as wrong. The ECCV Caption paper found that this
  changes the system ranking [8].
- The size of the distortion for rerankers was not measured in any source
  read here. MacAvaney and Soldaini show that predicted labels can repair
  the system ranking in this setting [24].

### Questions for other issues

- Which rerankers accept 100 candidates in one request, and at what latency?
  See #3 (Research: stack).
- How is segment text generated for QVHighlights, and at what cost? See
  #3 (Research: stack).

### Unverified claims

- The debate on averaging RR: Fuhr (SIGIR Forum, 2017) and Sakai's response
  (2020). Only secondary descriptions were read.
- Sakai (2007), "Alternatives to bpref", was cited through Fröbe et al.
  [25]; the paper itself was not read.
- Järvelin and Kekäläinen (2002), the nDCG paper, was cited through the
  trec_eval source [4]; the paper itself was not read.
- Whether Balog et al. [12] use the BM25 top 100. Their oracle value matches
  JointRank's top-100 value [11].
- The TREC DL 2020 overview.

## Sources

1. ir_measures, measures list: https://ir-measur.es/en/latest/measures.html
2. Craswell et al., Overview of the TREC 2019 Deep Learning Track:
   https://arxiv.org/abs/2003.07820
3. Thakur et al., BEIR (NeurIPS 2021), sections 3.3 and appendix:
   https://arxiv.org/abs/2104.08663
4. trec_eval source, `trec_eval.c` (options, `-c`, `-J`, `-l`), `m_ndcg.c`
   (gains) and `get_qrels.c` (integer grades):
   https://github.com/usnistgov/trec_eval
5. Järvelin and Kekäläinen, Cumulated gain-based evaluation of IR techniques
   (ACM TOIS, 2002): https://doi.org/10.1145/582415.582418
6. MS MARCO passage ranking, `ms_marco_eval.py`:
   https://github.com/microsoft/MSMARCO-Passage-Ranking
7. Luo et al., CLIP4Clip, section 4.1: https://arxiv.org/abs/2104.08860
8. Chun et al., ECCV Caption (ECCV 2022): https://arxiv.org/abs/2204.03359
9. Fuhr, Some Common Mistakes in IR Evaluation, and How They Can Be
   Avoided (SIGIR Forum), not read: https://doi.org/10.1145/3190580.3190586
10. Rosset et al., Optimizing Query Evaluations using Reinforcement Learning
    for Web Search (SIGIR 2018), NCG definition:
    https://arxiv.org/abs/1804.04410
11. Dedov, JointRank: Rank Large Set with Single Pass, tables 8 and 10:
    https://arxiv.org/abs/2506.22262
12. Balog, Metzler and Qin, Rankers, Judges, and Assistants (SIGIR 2025),
    section 4.2.3 and table 1: https://arxiv.org/abs/2503.19092
13. Santhanam et al., Moving Beyond Downstream Task Accuracy for IR
    Benchmarking: https://arxiv.org/abs/2212.01340
14. Hofstätter and Hanbury, Let's measure run time! (OSIRRC 2019):
    https://arxiv.org/abs/1907.04614
15. PyTorch, benchmark recipe:
    https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html
16. Cohere pricing FAQ, search unit: https://cohere.com/pricing
17. Voyage AI pricing, reranker token count:
    https://docs.voyageai.com/docs/pricing
18. OpenRouter rerank model pages (per search, per token):
    https://openrouter.ai/cohere/rerank-v3.5,
    https://openrouter.ai/voyageai/rerank-2.5
19. OpenRouter decisions endpoint and its catalog:
    https://openrouter.ai/docs/client-sdks/python/sdks/decisions/README.md,
    https://openrouter.ai/api/v1/models?output_modalities=decisions
20. Smucker, Allan and Carterette, A Comparison of Statistical Significance
    Tests for IR Evaluation (CIKM 2007):
    https://ciir-publications.cs.umass.edu/getpdf.php?id=744
21. Urbano, Lima and Hanjalic, Statistical Significance Testing in IR
    (SIGIR 2019), section 1.2: https://arxiv.org/abs/1905.11096
22. ranx, `ranx/meta/compare.py` and `ranx/statistical_tests/`:
    https://github.com/AmenRa/ranx
23. pytrec_eval, README and `examples/statistical_significance.py`:
    https://github.com/cvangysel/pytrec_eval
24. MacAvaney and Soldaini, One-Shot Labeling for Automatic Relevance
    Estimation (SIGIR 2023): https://arxiv.org/abs/2302.11266
25. Fröbe et al., Bootstrapped nDCG Estimation in the Presence of Unjudged
    Documents (ECIR 2023):
    https://downloads.webis.de/publications/papers/froebe_2023a.pdf
26. Sakai, Alternatives to Bpref (SIGIR 2007), not read:
    https://doi.org/10.1145/1277741.1277756
27. Thakur et al., Systematic Evaluation of Neural Retrieval Models on the
    Touché 2020 Argument Retrieval Subset of BEIR (SIGIR 2024):
    https://arxiv.org/abs/2407.07790
28. Lei, Berg and Bansal, QVHighlights / Moment-DETR (NeurIPS 2021),
    sections 3.1 and 5.1: https://arxiv.org/abs/2107.09609
29. moment_detr repo, `data/README.md`, `data/LICENSE` and the data files:
    https://github.com/jayleicn/moment_detr/tree/main/data
30. moment_detr, `standalone_eval/README.md` (test labels released):
    https://github.com/jayleicn/moment_detr/blob/main/standalone_eval/README.md
31. moment_detr, `standalone_eval/eval.py`:
    https://github.com/jayleicn/moment_detr/blob/main/standalone_eval/eval.py
32. moment_detr, repo README (license, evaluation pointer):
    https://github.com/jayleicn/moment_detr
33. moment_detr, `standalone_eval/utils.py` (`get_ap`, detection AP):
    https://github.com/jayleicn/moment_detr/blob/main/standalone_eval/utils.py
34. GitHub API, commit history of `data/highlight_test_with_gt.jsonl`:
    https://api.github.com/repos/jayleicn/moment_detr/commits?path=data/highlight_test_with_gt.jsonl

## What surprised me

_Left for the project owner to write._
