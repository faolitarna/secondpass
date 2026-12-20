# Presentation of reranker evaluation results

This note examines how readers can compare ranking quality, cost and latency.
It distinguishes published guidance from patterns in retrieval research and illustrative examples.

Status: draft.

## Data presentation principles

### Visual hierarchy and accessibility

Tableau recommends placing the most important view first. [1]
For a reader who must choose a Reranker, the first question may concern the cost of a quality gain.
For a reader who investigates failures, the frequency of losses may matter more.

The World Wide Web Consortium recommends a short identification and a detailed text equivalent for complex graphics.
It also requires another visual cue when colour conveys information. [3]
Direct labels and distinct symbols let readers identify methods without a colour key.
An adjacent table gives exact values to readers who cannot see the chart or use a pointer.

### Comparisons and uncertainty

The UK Office for National Statistics recommends explaining what uncertainty marks represent. [2]
In a reranking experiment, three kinds of variation can look similar on a chart.

| Display | What it describes | Limit |
|---|---|---|
| Range of Run means | How far the observed averages moved across repetitions. | Stable means can hide changes for individual Queries. |
| Distribution of differences per Query | How often and by how much one method outperformed another on the same Queries. | The distribution alone gives no confidence interval for the mean difference. |
| Confidence interval for a mean difference | The precision of an estimated difference under a statistical model. | Its interpretation depends on the sampling assumptions and calculation method. |

A paired comparison uses the same Queries for both methods.
When each method has repeated Runs, one approach averages its scores for each Query before comparing methods.
This gives each Query one vote even when methods have different numbers of Runs.

A table can put the estimated difference beside the adjusted p-value from a family of statistical tests.
The difference gives the size and direction of the effect.
A test that fails to establish a difference does not establish equal quality.

## Patterns in published evaluations

The following studies illustrate three ways to connect quality with the resources a method uses.
The last column gives an interpretation of each pattern.

| Published example | What the authors show | Strength and limit |
|---|---|---|
| BEIR, Figure 3 and Table 3 [4] | The figure compares retrieval methods with BM25. The table gives latency and memory estimates. | A common baseline makes gains visible across datasets. Readers must connect the quality and resource views themselves. |
| RankGPT, Table 11 [5] | The authors give tokens, requests and USD per Query together. | A common denominator makes workloads easier to compare. The rate alone cannot explain differences in the number of Documents per request. |
| BlockRank, Table 1 and Figure 4 [6] | The table compares ranking quality across datasets. The plot annotates quality with latency as the number of Documents changes. | The annotations connect quality and latency at each workload. A single workload gives no evidence about scaling. |

Taken together, the examples combine a visual comparison with exact values or conditions.
A figure can reveal a pattern across many observations.
For a few methods and several units, a compact table may answer the entire question.

## Illustrative patterns for reranking

All numbers below are synthetic. They illustrate how the choice of display changes what a reader can infer.

### Quality relative to a baseline and a ceiling

The score nDCG@10 measures ranking quality in the first ten positions.
Higher scores indicate better rankings.
The baseline is the original order of the Candidates.
The oracle orders those same Candidates by Grade to give the highest score possible with the available Grades.

~~~text
Mean nDCG@10
             Baseline                Oracle
                 |                      |
Method A         |           ●          |   0.65
Method B         |               ●      |   0.70
                 |                      |
                0.50        0.65       0.80
~~~

Both methods use the same Candidates. Method A gains 0.15 out of a possible 0.30.
It closes half the gap. Method B gains 0.20 and closes two thirds.
The reference lines show how much improvement remains possible within the Candidate set.
They cannot show which relevant Documents the First stage missed.

The share of the gap becomes undefined when the baseline already matches the oracle.
A signed difference still shows a regression in that case.
Separate panels with a common scale can accommodate methods that use different Candidate sets and ceilings.

### Frequency and size of gains

The next example compares each method with its baseline on 20 Queries.
Each symbol represents one Query. The centre line separates losses from wins.

~~~text
             Losses | Wins             Ties
Method A        <<< | >>>>>>>>>>>>>>     3
Method B     <<<<<< | >>>>>>>>>>>>>>     0
~~~

Both methods win 14 times. Method B loses twice as often.
The counts hide the size of each change.
A dot plot of signed differences places each Query relative to zero and reveals unusually large gains or losses.
Overlapping dots can hide repeated values. A count table preserves the exact number of ties.

A selected example can show how a Document moved into the first ten positions.
Selection by the largest gain makes the example useful for explaining that change.
It gives no estimate of how often the change occurs.

### Quality, cost and latency

The table shows one hypothetical workload with 100 Candidates per Query.
Latency covers successful Reranker Calls after the cold start.
The median marks the middle of the observed times. The 95th percentile (p95) describes the slower end.

| Method | Mean nDCG@10 | API cost (USD per 1,000 Queries) | Median (s) | p95 (s) |
|---|---:|---:|---:|---:|
| A | 0.65 | 0.40 | 0.30 | 0.50 |
| B | 0.70 | 0.60 | 0.25 | 0.80 |

Method B has higher quality and a lower median latency.
Method A costs less and has a lower p95.
A reader with a p95 limit of 0.60 seconds can rule out B for this workload.
The median alone would hide that constraint.

Total spend depends on the number of repetitions.
A rate divides billed charges, including billed retries, by completed Query executions and scales the result to a common volume.
An unknown charge makes the total uncertain.
Zero API charges for a local model say nothing about hardware costs.
A ratio of quality to API cost has no defined value at zero cost.

A range of p95 values across Runs describes variation among Runs.
It does not give the p95 of all Calls together.
Hardware, workload and the treatment of retries affect which latency figures readers can compare.

## Technical options

Altair supports both static images and interactive HTML through its chart output formats. [7]
Offline operation and interaction depend on different properties of the output.

| Format | How it works | Trade-off |
|---|---|---|
| Static SVG in HTML | The vl-convert library renders the chart before the reader opens the file. | The browser can display the chart without JavaScript. Readers cannot change the selection. |
| Interactive HTML with embedded libraries | Altair embeds the JavaScript libraries with `inline=True`. The browser draws the chart. | Readers can explore the data offline if the file also contains the data and other assets. The file grows and requires JavaScript. |

An SVG renderer in the browser still uses JavaScript to draw the chart.
The final image can look identical to a static SVG.
The difference matters when a reader opens the report with scripts disabled.

A static comparison keeps the same evidence visible to every reader.
Interaction helps when readers need different subsets or pairs of methods.
If a tooltip contains the only copy of a value, a static export can lose that information.

## Open questions and sources

### Open questions

- At what number of methods does an interactive comparison help readers find a trade-off faster than a table?
- How often do readers mistake a range of Run means for a confidence interval?
- Which display helps readers notice rare large regressions when most Queries improve?

### Sources

1. [Tableau, visual hierarchy](https://www.tableau.com/visualization/data-visualization-best-practices).
2. [Office for National Statistics, uncertainty in charts](https://service-manual.ons.gov.uk/data-visualisation/guidance/showing-uncertainty-in-charts).
3. World Wide Web Consortium, [complex images](https://www.w3.org/WAI/tutorials/images/complex/) and [use of colour](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html).
4. [BEIR, page 8](https://arxiv.org/pdf/2104.08663#page=8).
5. [RankGPT, page 19](https://aclanthology.org/2023.emnlp-main.923.pdf#page=19).
6. [BlockRank, page 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/34214915cff4262656c830c2930972e6-Paper-Conference.pdf#page=9).
7. [Altair, chart output formats](https://altair-viz.github.io/user_guide/saving_charts.html).
