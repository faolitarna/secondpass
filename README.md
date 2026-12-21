# secondpass

A search system often works in two passes. The first pass finds candidates
fast. A reranker then reads each candidate together with the query and puts the
best ones first.

This project measures when the second pass pays off. It compares a local
cross-encoder, a dedicated reranker and a general decision model on existing
search datasets. The last two go through OpenRouter.

Work is tracked in GitHub Issues. Research notes are in `research/`. See
`AGENTS.md` for the research question, and
`docs/reranker-comparison-design-and-predictions.md` for the design of the
comparison and the predictions.

## Initial experiment findings

<img src="results/all-judged/quality.png" alt="Mean nDCG@10 on the 97 judged queries: local BM25 0.493, BGE reranker 0.710, Cohere 0.729, Jev 0.726, oracle order of the same candidates 0.887." width="680">

Each reranker reordered the same 100 BM25 candidates for 97 judged TREC Deep
Learning queries.

- **Reranking pays off.** nDCG@10 rises from 0.49 with BM25 alone to between
  0.71 and 0.73. That closes more than half of the gap to the best possible
  order.
- **The three rerankers tie.** The differences between them are not
  significant.
- **Choose between cost and speed.** The local BGE model has no API cost and
  takes 2.5 s per query. The API rerankers take 0.3 to 0.5 s and cost $0.44
  to $0.61 per 1,000 queries.
- **The first stage sets the limit.** BM25 finds 54% of the relevant
  documents. A perfect order of its candidates scores 0.887, so a reranker
  alone cannot go higher.

The full all-judged report is in this repo at
[`results/all-judged/report.html`](results/all-judged/report.html). It adds
latency, consistency, significance and examples of single queries. GitHub
shows the file as source code. To read it, download the file or clone the
repo, and open the file in a browser. It works offline.

The [design document](docs/reranker-comparison-design-and-predictions.md#results-2026-12-21)
compares these results with the predictions.

## Setup

You need uv and mise. Then run these commands once in the repo folder:

    mise install
    uv sync
    uv run prek install

`mise install` installs Java 21 (`mise.toml`). `uv sync` installs Python 3.14
and the dependencies. `uv run prek install` turns on the git hooks. Before
each commit, prek runs `./run-code-checks` and a check for private keys.
Before each push, it runs `uv audit`. Git does not turn on hooks from a cloned
repo by itself, so each clone needs this step once.

`retrieve` and the tests of our BM25 need `JAVA_HOME`. A shell with mise
activated sets it. In other shells, put `mise exec --` before the command.

The API rerankers need an OpenRouter API key. Copy `.env.template` to `.env`
and add the key. Git ignores `.env`. The other commands do not need the key.

## Usage

There is one command for each step of the pipeline:

    uv run secondpass retrieve
    uv run secondpass rerank
    uv run secondpass evaluate

`uv run secondpass --help` lists the commands, and `--help` after a command
shows its options.

Each command takes `--subset development` (the default: the 10 queries of
`subsets/development.txt`) or `--subset all-judged` (the 97 judged queries).

Use `rerank --runs N` to make N Runs of a Variant. Run the same command to
resume. To start over, move the Variant’s `current` folder out of
`local/runs/<subset>/<variant>/`.

`results/<subset>/` holds `scores.json`, First stage measurements, and
`report.html`. Run files, Call logs, and Variant measurements go to
`local/runs/<subset>/`. Git ignores `local/` and `results/development/`.
`evaluate` prints links to two self-contained reports. Both work offline.

- Open `results/<subset>/report.html` to share the results. Its SVG charts
  work without JavaScript.
- Open `local/reports/<subset>/report.html` with JavaScript enabled. Point
  to a method in the quality chart to see its Run scores. Point to a method
  in a cost or latency chart to highlight it in both. Point to a Query to
  compare it across the rerankers.

The first `retrieve` downloads MS MARCO (about 1 GB, 3.8 GB unpacked), the
Published run and Terrier's Java files (113 MB) into `local/`. Then it builds
the index in `local/index/` (1.4 GB). On an Apple M1 Pro with 16 GB of RAM, the
build took 5 min 54 s, with a peak of 4.2 GB of RAM. The first `rerank`
downloads bge-reranker-v2-m3 (about 2 GB) into the Hugging Face cache.

`retrieve` and `rerank` keep an index or a Run that exists. Each one has a
record of what made it. If that changed, `retrieve`, `rerank` or `evaluate`
stops and names the file or folder to delete. It does not rebuild by itself.
To rebuild a Variant Run from its Call log, delete the Run file.
To repeat the Calls, delete both the Run file and its Call log.
Repeating paid Calls costs money. A Run without its document text file is
not complete, so `retrieve` makes it again. `evaluate` writes its output
again each time.

### Evaluation

`evaluate` saves the scores for each Query in `scores.json`. Both reports
show the same quality measurements. `evaluate` prints the paths it wrote.

- For each Run, nDCG@10 measures how well the ranking puts Documents with high
  Grades first. Judged@10 shows the fraction of the first ten Documents that
  have a Grade.
- For each First stage, Recall@100 shows the fraction of all known relevant
  Documents in the first 100 Candidates. Grades 2 and 3 count as relevant.
  Oracle nDCG@10 shows the best score those Candidates can achieve when
  ordered by Grade.
- For each Variant, `evaluate` averages the completed Runs for each Query.
  It reports the mean change in nDCG@10 from local BM25. To calculate the
  share of headroom closed, it divides the total change by the total gap
  between local BM25 and its oracle. Losses count even when local BM25
  matches the oracle. If the total gap is zero, the share is undefined.

The examples show the largest improvement, the largest regression and the
most remaining headroom across individual Runs. Each example shows how up
to three Documents changed rank. When one Query and Run is an example for
two titles, the report shows it once, with one Document table for each
title.

The main report shows the paired differences from local BM25 and between
rerankers, with Holm-adjusted p-values. The appendix shows Run variation,
the full comparisons and the test method. The cost section gives API
charges in USD per 1,000 Query executions. Billed retries add cost.
Local computation incurs no API charge.

For each Variant, the report pools successful Call times across completed
Runs. It excludes the first Query of each Run, failed attempts and retry
delays. The median (p50) and the 95th percentile (p95) describe these
pooled times. The appendix gives the measurements for each Run.

## Known limits

- The peak RAM measurement, and so the index build, works on macOS only.
- The check for a stale file does not find a change of code that changes no
  recorded value.
- On a new clone, pytest skips the tests of our BM25 until `retrieve`
  downloads the Java files.
