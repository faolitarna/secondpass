# Reranker comparison: design and predictions

This document defines what the comparison measures and how, and the
predictions that were written before the runs. Read it before you change what
is measured or reported. Most decisions have a date. The
document describes the full target; the open issues track the parts that the
code does not have yet.

Status: in review.

## Rules for this document

- Add a decision here only when it changes what is measured, compared or
  reported. Implementation details go in the code, and the reasons for
  architecture choices go in `docs/adr/`.
- Write a hypothesis and its predicted numbers before the run that tests it.
  Change a prediction only with a dated note, and keep the old value.
- The metrics of 2026-12-08 are the confirmatory set. A metric that is chosen
  after the results are seen is reported as exploratory (2026-12-13).

## Pipeline

- The First stage is BM25. Each Reranker reorders the top 100 Candidates of
  the First stage.
- The Variants rerank only the Candidates of `local-bm25-pyterrier`. The
  Published run (`published-bm25-pyserini`) only checks the First stage.

## First stage

- BM25 runs in PyTerrier with k1 = 0.9 and b = 0.4 (the Anserini values),
  Porter stemming and the 33 stopwords of Lucene. The reason for PyTerrier is
  in `docs/adr/0001-pyterrier-for-bm25.md`. The parameters were set on 2026-12-12 and
  can change in a later experiment.
- The Published run checks the setup: castorini's BM25 top 100 for TREC DL,
  from the Hugging Face dataset `castorini/rank_llm_data`. The official TREC
  DL Candidates have no scores or ranks, so they cannot check a ranking. Our
  nDCG@10 on the 97 Queries must be within 0.02 of the Published run
  (2026-12-10). If there are differences, we look for an explanation
  (2026-12-12).

## Variants

The comparison has three Variants, one for each kind of Reranker, to
learn how each kind works. The models (2026-12-08):

1. Local cross-encoder: `BAAI/bge-reranker-v2-m3`.
2. Dedicated Reranker through the OpenRouter rerank endpoint:
   `cohere/rerank-5-pro`.
3. Decision model through the OpenRouter decisions endpoint, used as a
   relevance scorer: `typesafe/jev-1.14`. The comparison does not use the
   OpenAI API (2026-12-05).

The grilling of #13 (Jev Variant) set the Jev Variant on 2026-12-14. The
evidence is in `research/jev-request-layout.md`, and the exact values are in
`src/secondpass/variants/jev.py`.

- Layout B: one request for each Query. The `state` holds the Query and all
  Candidates in First stage order. There is one `noul` (yes/no) question for
  each Candidate, and the Candidates are sorted by the probability of yes.
  A later experiment can test another layout.
- Keys: the real Document IDs. Short keys such as D00 add complexity.
- Question sentence: the S1Rank sentence. A changed sentence makes a new
  Variant.
- Question type: `noul`. A later experiment can test the type `score`.

Each API Variant measures one model at one provider: Cohere for
rerank-5-pro, TypeSafe for Jev. OpenRouter can route a model to another
provider, which would change what the Variant measures. So the routing is
fixed, with fallbacks off, and the `rerank` command stops when a response
names another provider (2026-12-13).

Ties keep the First stage order in every reranked Variant, not the Document
ID order. Jev rounds P(yes) to two decimals, so many Candidates share a score.
The rule changes the scores in the Run by the smallest step, because
`ir_measures` sorts a Run again by score and Document ID
(`rank_keeping_order` in `src/secondpass/shared/runs.py`). The Call log keeps the
raw scores (2026-12-14).

Known bias: the dedicated Rerankers were likely trained on MS MARCO (not
checked), so TREC DL likely favours them. This experiment
accepts the bias. A later experiment on video descriptions can avoid it.

## Dataset and subsets

- The content comes from existing datasets with relevance labels.
- The dataset is TREC DL 2019 and 2020 together: 97 judged Queries
  (`msmarco-passage/trec-dl-2019/judged` and
  `msmarco-passage/trec-dl-2020/judged`) over the 8.8M MS MARCO Documents.
  The results are pooled over all 97 Queries. Grades 2 and 3 count as
  relevant in binary measures. The reason for this dataset is its
  text shape: short Queries and short Documents. The shape matters more than
  the domain, which can be mapped later. (2026-12-08)
- The Development subset (2026-12-09) holds 10 of the 97 judged Queries, 5
  from 2019 and 5 from 2020, drawn at random with a fixed seed. The Query IDs
  are committed in `subsets/development.txt`. The subset stays in the full
  evaluation, because nothing is tuned on it. #9 (Thin
  pipeline) set the subset.

## Metrics

The metrics were set on 2026-12-08. The latency details of 2026-12-18 refine
the latency definition of 2026-12-08. No prediction covers latency, so the
change touches no hypothesis.

- Quality: nDCG@10, with the Grade (0 to 3) as the gain. The cutoff of 10
  can change in a later experiment. Judged@10 is reported next to it; unlabelled documents count
  as not relevant. A later task can review the results and add labels.
- Candidate quality (2026-12-20). Calculate Recall@100 and oracle nDCG@10
  for local BM25 and the Published run. Recall@100 counts Grades 2 and 3
  as relevant. The oracle orders the actual Candidates by decreasing Grade.
  It uses the complete available Qrels to calculate nDCG@10.
  Each Reranker uses the Candidates of local BM25. Its improvement is the
  difference between its nDCG@10 and the score of local BM25.
- Headroom (2026-12-20). For each Query, average the nDCG@10 scores of the
  completed Runs of each Variant. Divide the sum of the improvements over
  local BM25 by the sum of the differences between the oracle and local BM25.
  Keep negative improvements, including losses on Queries where BM25 matches
  the oracle. If total headroom is zero, the share is undefined.
  #11 (Full quality metrics) set the ratio of totals.
- Significance: a paired t-test (scipy) on the per-query nDCG@10 for each of
  the six pairs of BM25 and the three Rerankers, with the Holm correction
  (statsmodels), and the count of Queries each Variant wins, ties and loses.
- Latency: the Reranker Call alone, per Query on its 100 Candidates, one
  request per Query for the API Variants. Only the successful attempt counts;
  the report counts retries apart. The first Query of a Run is the cold
  start, and p50 and p95 leave it out. The bge model load is reported apart.
  The report gives p50 and p95, with the hardware and the time of day
  (2026-12-18, #14 (Latency)).
- Cost: the sum of `usage.cost` per Run, and per 1,000 Queries. `usage.cost`
  is read as USD; this is an inference from the credit docs of OpenRouter. If
  a response has no cost, the report shows the cost as unknown. The local
  Variant counts as $0, with its run time.
- Latency by Variant (2026-12-20). #16 (Report: charts and export) set
  pooled percentiles. The report excludes
  the cold start of each Run. It pools successful Call times by Variant
  to calculate p50 and p95. The appendix retains the per-Run values.
- Cost by Variant (2026-12-20). The report sums unrounded API charges
  across completed Runs, including billed retries. It divides this total
  by the number of Query executions across those Runs. It multiplies the
  result by 1,000. Retries do not increase the denominator.
- Run-to-run noise (2026-12-20). Each Variant runs three times in the full
  experiment. This includes the local BGE Variant. The decision is
  from #11 (Full quality metrics).
  Each Variant’s nDCG@10 is the mean of the three Runs. The report shows
  the range of the Run means and the mean per-query change between Runs.

## Report

`evaluate` writes the report, so the report always matches the scores
(2026-12-13).

- The report is HTML from a Jinja2 template, with Altair charts.
  It follows good practices for data visualisation.
- Both reports retain the examples from #11 (Full quality metrics) (2026-12-20).
  The report includes up to three exploratory examples across all completed Runs.
  They illustrate the largest improvement, the largest regression and the
  most remaining headroom. Each example shows one actual Run and at most
  three Documents. The examples illustrate individual outcomes. The aggregate
  comparison uses the mean across Runs.

  The HTML report shows numerical results and rank movements. Evaluation
  uses deterministic calculations and selection rules.
- #16 (Report: charts and export) introduces two files.
  Git ignores the local interactive file with Vega embedded. An exported file
  with SVG charts via vl-convert is committed. Run files and document text
  are not committed (2026-12-12).
- Report layout (2026-12-20). The layout combines the three findings
  from prototype B with the side-by-side layout from C. Both offline reports use one architecture diagram and
  four charts.
- Charts (2026-12-20). The first chart compares mean quality with local BM25 and
  its oracle. Two scatter plots compare quality with API cost and median
  latency. The fourth chart shows the change from local BM25 for each
  Query. The local report links the highlights across related charts.
- Reading order (2026-12-20). Each section answers its question beside its
  evidence. Limits answers in prose with the oracle ceiling. An Example that
  fills two titles appears once. Six collapsed appendix parts hold the
  definitions, Run measurements, coverage, full comparisons, per-Run cost
  and latency, and model IDs.
- Terminal output (2026-12-20). `evaluate` prints only the files it wrote.
  No output contains original Query or Document text; #25 (Interactive
  exploration of individual Queries) covers its local inspection. The
  terminal does not repeat what the report shows.

## Hypotheses and predictions

The predictions for the pooled 97 Queries (2026-12-08) come from Gruber 2026,
Table 14 (`research/decision-model-scoring.md`). They are not
independent estimates by the author of this project.

- H1, reranking pays off: each Reranker beats BM25 (about 0.49)
  significantly after the Holm correction, and closes at least 20% of the
  headroom between BM25 and the oracle.
- H2, quality: rerank-5-pro about 0.73 or higher (Gruber measured Cohere
  Rerank 4 Pro; he did not test Rerank 5), then Jev about 0.71, then
  bge-reranker-v2-m3 about 0.70. Cost per 1,000 Queries: bge $0, rerank-5-pro
  about $0.40, Jev about $1.70. Latency: not predicted; no source measures
  bge on a Mac.
- H3, decision model against dedicated Reranker: Jev is about 0.02 below
  rerank-5-pro, not significant after the Holm correction.
- Note (2026-12-15): Gruber measured Jev in layout C (one request per
  Candidate) with his own question sentence. The Jev Variant uses layout B
  and the S1Rank sentence (`research/jev-request-layout.md`). Its expected
  cost is about $0.60 per 1,000 Queries, not $1.70. The predictions stay as
  they are. The report gives the difference from Gruber's numbers as
  exploratory.

The predictions for `local-bm25-pyterrier` were written on 2026-12-12, before
the first full build: nDCG@10 0.48 (0.47 to 0.50) on the 97 Queries,
indexing time 7 minutes (6 to 9), and peak memory footprint 4 GB (3 to 5).

### Results (2026-12-21)

The full experiment ran on the All-judged subset, with three Runs for each
Variant. The values come from `results/all-judged/report.html`. The verdict
is in this document and not in the report, because the predictions belong to this one
experiment.

| Prediction | Predicted | Measured | Verdict |
|---|---|---|---|
| H1, reranking pays off | Each Reranker beats BM25 (about 0.49) after the Holm correction, and closes at least 20% of the headroom | Local BM25 0.493. Holm-adjusted p: bge 2.7 × 10⁻¹⁵, rerank-5-pro 5.6 × 10⁻¹⁶, Jev 2.2 × 10⁻¹⁶. Headroom closed: bge 55.0%, rerank-5-pro 59.8%, Jev 59.0% | Held |
| H2, quality | rerank-5-pro about 0.73 or higher, then Jev about 0.71, then bge about 0.70 | rerank-5-pro 0.729, Jev 0.726, bge 0.710. No difference between Rerankers is significant (Holm-adjusted p 0.29 to 0.70) | Partly held. The order matches, but the data does not establish it. rerank-5-pro is 0.001 below its threshold. Jev is 0.016 above its prediction, and bge is 0.010 above |
| H2, cost per 1,000 Queries | bge $0, rerank-5-pro about $0.40, Jev about $1.70. The note of 2026-12-15 expects about $0.60 for Jev | bge $0, rerank-5-pro $0.44, Jev $0.61 | Held for bge and rerank-5-pro. Jev matches the note's expected $0.60, not the prediction of $1.70 |
| H3, decision model against dedicated Reranker | Jev about 0.02 below rerank-5-pro, not significant | Jev 0.003 below rerank-5-pro, Holm-adjusted p 0.702 | Held. The gap is smaller than predicted |
| `local-bm25-pyterrier` nDCG@10 | 0.48 (0.47 to 0.50) | 0.493 | Held |
| `local-bm25-pyterrier` indexing time | 7 minutes (6 to 9) | 5 minutes 54 seconds | Not held. The build was faster than the range |
| `local-bm25-pyterrier` peak memory footprint | 4 GB (3 to 5) | 4.2 GB | Held |

Latency was not predicted. The measured median Call times are bge 2.48 s,
rerank-5-pro 0.52 s and Jev 0.35 s, on an Apple M1 Pro with 16 GB of RAM.
