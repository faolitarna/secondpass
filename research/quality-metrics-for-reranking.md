# Quality metrics for reranking

This note examines how to explain a change in ranking quality for #11 (Full quality metrics).
It separates the effect of Candidate selection from the effect of ordering.
All examples use invented numbers.

Status: reviewed.

## Research question and experiment constraints

How much can a Reranker improve the first ten results with the Documents that BM25 found?

The [experiment design][1] combines 97 Queries from the 2019 and 2020 TREC Deep Learning tracks.
Local BM25 selects 100 Candidates per Query.
Each [Reranker][2] changes their order.
The Published run checks local BM25.

The Qrels give the known Grades for each Query.
A missing Grade limits what we can conclude about a Document.

## Ranking quality and alternative metrics

Normalized discounted cumulative gain at rank ten (nDCG@10) rewards higher Grades near the top.
It divides the discounted gain of the first ten results by the best possible gain from the Qrels.
The [TREC evaluation code][3] uses each Grade directly as the gain.
The [2019 track overview][4] explains why TREC chose this Metric.

Consider two rankings that start with Grades 3 and 2, then 2 and 3.
Suppose all later ranks match.
Both rankings have their first relevant Document at rank one.
Both contain the same number of relevant Documents in the first ten.
Only the first ranking puts the better answer first.

Mean reciprocal rank rewards the first relevant result.
Precision at ten counts the fraction of relevant results in the first ten.
Binary mean average precision rewards early relevant results across ranks.
All three [Metrics][5] give the two rankings equal scores.
Graded nDCG@10 favors the first ranking.

## Candidate coverage and oracle ranking

Recall@100 gives the fraction of all known relevant Documents that BM25 retrieves in its first 100 results.
For binary Metrics, [2019][6] and [2020][7] count Grades 2 and 3 as relevant.
Grade 1 still contributes to graded nDCG@10.

The oracle orders the actual Candidates by decreasing Grade.
It gives zero gain to a Document without a Grade, as the experiment does.
It uses the same denominator as the original ranking, including Grades outside the Candidate set.

Suppose a Query has 100 known relevant Documents.
BM25 finds 20 of them, including ten with Grade 3.
Recall@100 is 20%, yet the oracle scores 1.00.
The best ten Candidates already match the best ten known answers.

## Headroom and aggregation

Headroom is the difference between the oracle score and the local BM25 score.
Hypothesis H1 in the [design][1] requires a statistically significant improvement and at least 20% of the headroom.
The aggregation rule can change the verdict.

| Query | BM25 | Reranker | Oracle | Gain | Headroom | Share closed |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.20 | 0.25 | 0.80 | 0.05 | 0.60 | 8.3% |
| B | 0.80 | 0.85 | 0.90 | 0.05 | 0.10 | 50.0% |

The mean of the two percentages is 29.2%.
The ratio of total gain to total headroom is 0.10 / 0.70, or 14.3%.
Only the first calculation meets the 20% threshold.
This example tests the arithmetic alone.

I recommend the ratio of totals.
It answers how much of the available improvement the Reranker recovered across all Queries.
A Query with more headroom has more influence on this percentage.

For each Query $q$, average the nDCG@10 scores of the completed Runs of one Variant.
Call this mean $R_q$. Let $B_q$ and $O_q$ denote the local BM25 and oracle scores for that Query.
Sum the differences across Queries before dividing.

$$
\frac{\sum_q (R_q - B_q)}{\sum_q (O_q - B_q)}
$$

The [RCT-MARS study][9] reports the share of the gap between a retrieval baseline and an oracle that a routing method closes.
Its aggregate scores give (0.487 − 0.465) / (0.599 − 0.465), or 16.4%.
Its oracle selects a retrieval method for each Query.
The Secondpass oracle orders the Candidates of a fixed First stage.
This example provides research precedent. It does not establish an industry standard for evaluating Rerankers.
[PhysPort][10] compares the two aggregation rules in education research.

If BM25 matches the oracle, a Reranker can still lose points.
Keep that loss in the total gain.
If total headroom is zero, report the share as undefined and show the absolute change.

## Evaluation reliability

TREC [pools Documents for assessment][4].
Judged@10 gives the fraction of the first ten Documents that have a Grade [5].
A Document with Grade 0 counts toward coverage.
A Document without a Grade contributes zero gain and counts as a Hole.

Suppose a Reranker moves two Holes into a fully judged top ten.
Judged@10 falls from 100% to 80%.
The score cannot tell us whether either Document answers the Query.
Even full coverage at ten leaves uncertainty about Candidates below rank ten.

## Per-query diagnostics

Compare two Queries with the same improvement in nDCG@10.

| Query | BM25 | Reranker | Oracle | Remaining headroom |
|---|---:|---:|---:|---:|
| C | 0.20 | 0.25 | 0.90 | 0.65 |
| D | 0.20 | 0.25 | 0.30 | 0.05 |

For C, inspect which high-grade Candidates the Reranker left below the first ten.
Also check the order within the first ten.
For D, even perfect ordering adds only 0.05 under the available Grades.
Inspect which high-grade Documents BM25 missed.
Check for Holes before drawing conclusions about either system.

## Recommendations and open questions

Keep nDCG@10 as the primary Metric.
Show Judged@10 for each Run and report Recall@100 and the oracle once per Candidate set.
Compare each Variant with local BM25.
Use the [existing paired comparisons][8] for significance.
Show examples of gains and losses as exploratory analysis.

The [experiment design][1] specifies which examples the report selects.

What evidence would justify collecting more Grades?
The sources below establish no coverage threshold for this experiment.

## Sources

1. [Experiment design and predictions][1]
2. [Reranker implementation][2]
3. [TREC evaluation code for nDCG][3]
4. [TREC 2019 Deep Learning track overview][4]
5. [ir_measures Metric definitions][5]
6. [TREC 2019 relevance judgments][6]
7. [TREC 2020 relevance judgments][7]
8. [Paired comparisons in Secondpass][8]
9. [RCT-MARS study of retrieval routing][9]
10. [PhysPort comparison of normalized gains][10]

[1]: ../docs/reranker-comparison-design-and-predictions.md
[2]: ../src/secondpass/variants/rerank.py
[3]: https://github.com/usnistgov/trec_eval/blob/master/m_ndcg_cut.c
[4]: https://arxiv.org/pdf/2003.07820
[5]: https://ir-measur.es/en/latest/measures.html
[6]: https://trec.nist.gov/data/deep2019.html
[7]: https://trec.nist.gov/data/deep2020.html
[8]: ../src/secondpass/report/comparison.py
[9]: https://assets-eu.researchsquare.com/files/rs-9132181/v1_covered_13896015-a367-4588-9e13-0dfb97773db2.pdf
[10]: https://www.physport.org/fti/recommendations/Entry.cfm?ID=93334
