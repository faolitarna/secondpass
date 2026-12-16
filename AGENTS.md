# secondpass

Experiments on rerankers: models that reorder the candidates of a first search
pass.

## Goal

Learn how BM25 and rerankers work by building a simple pipeline. It reranks
BM25 results with 2 or 3 rerankers on one dataset and shows the measured
results. Learning comes first. AI writes most of the code.

## Research question

When does reranking pay off, and which reranker gives the best quality per cost
and per unit of latency?

Sub-question: can a general decision model replace a dedicated reranker?

## Settled decisions

Add a line here only when the owner states the decision. Quote the owner's
words, with the date.

- The first stage is BM25.
- The candidate rerankers are:
  1. A local open cross-encoder.
  2. A dedicated reranker through the OpenRouter rerank endpoint.
  3. A decision model through the OpenRouter decisions endpoint, used as a
     relevance scorer. The owner: "I don't want openai api at all."
     (2026-12-05)

  The MVP uses all three. The owner: "i'd like 3, makes sense to learn
  all". The models (2026-12-08):

  1. Local: `BAAI/bge-reranker-v2-m3`, a classic encoder cross-encoder.
     The owner: "let's try the bge reranker then".
  2. Rerank endpoint: `cohere/rerank-5-pro`. The owner: "let's take
     rerank-5-pro".
  3. Decisions endpoint: `typesafe/jev-1.14`. The owner: "let's start with
     jev". One request per query, in layout B (2026-12-14): the `state`
     holds the query and all Candidates, with one `noul` (yes/no) question
     per candidate. The candidates are sorted by the probability of yes. The
     owner: "Yeah, A3 now other layout maybe in the future" (A3 was the name
    of layout B in the grilling). The details are
     under "The Jev Variant".

  Known bias: the dedicated rerankers were likely trained on MS MARCO (not
  checked), so TREC DL likely favors them. The owner accepts it: "in the future run it on video
  descriptions, then it will be fair".
- Each reranker reorders the top 100 candidates of the first stage.
- The content comes from existing datasets with relevance labels.
- The dataset is TREC DL 2019 and 2020 together: 97 judged queries
  (`msmarco-passage/trec-dl-2019/judged` and
  `msmarco-passage/trec-dl-2020/judged`) over the 8.8M MS MARCO documents.
  The results are pooled over all 97 queries. Grades 2 and 3 count as
  relevant in binary measures; nDCG@10 uses the grades 0 to 3. The owner
  chose by the text shape, short queries and short documents: "shape more
  important, domain can be mapped later". On TREC DL: "I'm fine with using
  it." On the years: "just combine everything". (2026-12-08)
- The development subset (2026-12-09): 10 of the 97 judged queries, 5 from
  2019 and 5 from 2020, drawn at random with a fixed seed. The query IDs are
  committed. The subset stays in the full evaluation, because nothing is
  tuned on it. The owner chose it in the grilling of #9.
- The metrics (2026-12-08):
  - Quality: nDCG@10, with the grade as the gain. The owner: "10 is fine
    for now". Judged@10 is reported next to it; unlabelled documents count
    as not relevant. The owner: "reviewing and labeling more may be follow
    up task, not MVP".
  - Ceiling of BM25: Recall@100 and the oracle nDCG@10. Each reranker also
    gets the share of the headroom it closes: (reranker − BM25) /
    (oracle − BM25).
  - Significance: a paired t-test on the per-query nDCG@10 for each of the
    six pairs of BM25 and the three rerankers, with the Holm correction,
    and the count of queries each Variant wins, ties and loses.
  - Latency: the reranker call alone, per query on its 100 candidates, one
    request per query for the API Variants. The warm-up queries are excluded
    and reported as the cold start. The report gives p50 and p95, with the
    hardware and the time of day.
  - Cost: the sum of `usage.cost` per run, and per 1,000 queries. The local
    Variant counts as $0, with its run time.
  - Run-to-run noise: each API Variant runs three times. The owner: "three it
    is". Its nDCG@10 is the mean of the three runs. The report shows the
    range of the run means and the mean per-query change between runs.
- The stack (2026-12-08):
  - Data: `ir_datasets`.
  - BM25: PyTerrier, with k1 = 0.9 and b = 0.4 (the Anserini values), Porter
    stemming and the 33 stopwords of Lucene. It replaces bm25s, whose index
    build needs about 15 GB of RAM for MS MARCO (extrapolated from 4M
    documents). The owner: "I'd like to try with PyTerrier, just for fun to
    learn something not most well known." (2026-12-12). On the parameters:
    "yep, and we can change the parameters right?" mise installs Java, and
    `mise.toml` selects Temurin 21. The Published run checks the setup:
    castorini's BM25 top 100 for TREC DL, from the Hugging Face dataset
    `castorini/rank_llm_data`. Its nDCG@10 (0.5058 for 2019, 0.4796 for 2020)
    matches Anserini with these parameters. The official TREC DL candidates
    have no scores or ranks, so they cannot check a ranking. The owner: "Yes,
    use them" (2026-12-10). Our nDCG@10 on the 97 queries must be within 0.02
    of the Published run. The owner: "we need to check, maybe there are
    differences that we can explain?" (2026-12-12)
  - First stage: one interface with two adapters, `local-bm25-pyterrier` and
    `published-bm25-pyserini`. Each Run has the name of its adapter. The Variants
    rerank only the Candidates of `local-bm25-pyterrier`. The owner:
    "bm25-published should be published-bm25 and the tech stack identifier
    used" (2026-12-12).
  - Local reranker: sentence-transformers `CrossEncoder`. The model is pinned
    to one commit of its Hugging Face repository (`REVISION` in
    `src/secondpass/bge.py`), so that every machine loads the same weights.
    The owner: "Pin it first and document that this is pinned." (2026-12-11)
  - API rerankers: the official `openrouter` Python SDK, with a pinned
    version.
  - Evaluation: ir_measures for the metrics, scipy for the paired t-test,
    statsmodels for the Holm correction.
  - Orchestration: one Python CLI with Typer and Rich, with one command per
    step: `retrieve`, `rerank`, `evaluate`. `evaluate` also writes the
    report, so the report always matches the scores. The owner: "Yes I want
    to merge them." (2026-12-13) Steps pass run files. `retrieve` and
    `rerank` skip work whose output exists. The owner:
    "python, with typer, and nice terminal with colors, proper docu etc.,
    progress bars etc." `retrieve`, `rerank` and `evaluate` stop on a stale
    index or Run and do not rebuild it. A file is stale if its record does
    not match the current settings and inputs. The owner: "stoping is the way
    to go, rebuildin g should be concious command" (2026-12-13).
  - Report: HTML from a Jinja2 template, with Altair charts. A local
    interactive file with Vega embedded is gitignored; an exported file
    with SVG charts via vl-convert is committed. Run files and document text
    are not committed. The owner (2026-12-12): "I don't want them on git."
    The owner: "html file as output … good
    practices for data visualisation"; on Altair: "let's us altair, nice".
- The Python setup (2026-12-09), from `research/python-practices.md`:
  - Layout: the uv default, with the package in `src/secondpass/`.
  - Python 3.13.
  - One main dependency list, with torch and sentence-transformers in it.
    Heavy libraries are imported inside the function that uses them, so
    that `--help` stays fast.
  - Config: pydantic-settings, which reads the `.env` file through
    `env_file`. The API key is optional at start; the API commands check
    it.
  - Saved API responses: pytest-recording, with the `authorization` header
    filtered out of the cassettes. The owner: "Yes, pytest-recording".
  - Git hooks: prek, as a dev dependency. `.pre-commit-config.yaml` comes
    from the home coding kit. Before each commit, it runs the prek check for
    private keys and `./run-code-checks`. Before each push, it runs
    `uv audit`. From `research/prek-git-hooks.md`. The owner: "I approve
    using prek". On the kit: "bring secondpass up to speed with this
    patterns" (2026-12-09).
- The hypothesis and the predictions (2026-12-08), for the pooled 97
  queries. They come from Gruber 2026, Table 14
  (`research/decision-model-scoring.md`). The owner: "I have no
  intuition".
  - H1, reranking pays off: each reranker beats BM25 (about 0.49)
    significantly after the Holm correction, and closes at least 20% of
    the headroom between BM25 and the oracle. The owner: "20% more is
    good".
  - H2, quality: rerank-5-pro about 0.73 or higher, then Jev about 0.71,
    then bge-reranker-v2-m3 about 0.70. Cost per 1,000 queries: bge $0,
    rerank-5-pro about $0.40, Jev about $1.70. Latency: not predicted; no
    source measures bge on a Mac.
  - H3, decision model against dedicated reranker: Jev is about 0.02 below
    rerank-5-pro, not significant after the Holm correction.
  - Note (2026-12-15): Gruber measured Jev in layout C (one request per
    Candidate) with his own question sentence. The Jev Variant uses layout B
    and the S1Rank sentence (`research/jev-request-layout.md`). Its
    expected cost is about $0.60 per 1,000 queries, not $1.70. The
    predictions stay as they are. The report gives the difference from
    Gruber's numbers as exploratory. The owner: "yes we can change notes if
    it makes sense".
- Predictions for Own BM25 (2026-12-12), written before the first full
  build: nDCG@10 0.48 (0.47 to 0.50) on the 97 queries, indexing time
  7 minutes (6 to 9), peak memory footprint 4 GB (3 to 5).
- The metrics of 2026-12-08 are the confirmatory set. A metric that is
  chosen after the results are seen is reported as exploratory. The owner
  approved it (2026-12-13): "Yes, start this please".
- The Variant seam and the Cohere Variant (2026-12-13), from the grilling of
  #12 (Cohere Variant):
  - Name: a compared Reranker setting is a Variant. The earlier term was
    Arm. The owner: "variant would work way better". The name is the route
    and the full model ID, with `/` replaced by `-`:
    `local-baai-bge-reranker-v2-m3`, `openrouter-cohere-rerank-5-pro` and
    `openrouter-typesafe-jev-1.14`. The owner: "variant can't be just
    cohere, we need to add rerank-5-pro".
  - The seam comes first, inside #12. One module runs any Variant. Each
    Variant is one entry in a table, with its name, record, loader and First
    stage. bge and a fake Variant move behind the seam before Cohere is
    added. The owner: "rearchitecting first is fine".
  - An adapter only scores. It returns the scores and, if it has them, the
    usage. The seam times each attempt and writes the Call log. The warm-up
    rule belongs to #14 (Latency).
  - The Call log has one line for each attempt: the seconds, the status, the
    cost, `search_units`, `total_tokens` and the scores. A stopped `rerank`
    command resumes from it. The seam writes the Run file only when every Query is
    in the log.
  - The seam turns off the retries of the SDK and makes its own. It retries
    429, 5XX and timeouts up to 3 times. It waits for `Retry-After` when the
    response gives it. It stops on 401 and 402. The owner: "I want to see
    retries".
  - The Cohere request: one request for each Query, with the texts as plain
    strings, `top_n` equal to the number of Candidates, and a timeout of
    30 s. The adapter maps the results by `index` and stops if an index is
    missing. The provider is fixed to Cohere, with fallbacks off. If the
    response names another provider, the `rerank` command stops. The owner:
    "of course it needs to be fixed, no automatic rerouting here in the
    experimetn". The
    record holds the provider, the timeout and the exact SDK version.
  - Cost: `usage.cost`, read as USD. This is an inference from the credit
    docs of OpenRouter. If a response has no cost, the Call log holds `null`
    and the report shows the cost as unknown. The local Variant logs a cost
    of 0.
  - Checks: the bge Run from the seam must have the same ranking and
    nDCG@10 as the old bge Run on the Development subset. The fake Variant
    covers the seam and CLI tests. The cassettes cover only the Cohere
    adapter.
- The Jev Variant (2026-12-15), from the grilling of #13 (Jev Variant). The
  evidence is in `research/jev-request-layout.md`.
  - Layout B: one request for each Query. The `state` is
    `{"query": <query text>, "documents": {<Document ID>: <Document text>, …}}`,
    with all Candidates in First stage order. There is one `noul` question
    for each Candidate, and the question name is the Document ID. One Call is
    one request, as for Cohere. Layouts A and C may come later as other
    Variants. The owner: "Yeah, A3 now other layout maybe in the future"
    (2026-12-14). A3 was the name of layout B in the grilling.
  - Keys: the real Document IDs, not D1 to D100. The owner: "I don't have
    preference to D00 keys, extra complexity".
  - Question sentence: the S1Rank sentence, with `{doc}` replaced by
    `documents.<Document ID>`: "Is document `{doc}` relevant to the `query`?
    Relevant means it answers the query or contains information that
    directly addresses it." The record holds the exact sentence. A changed
    sentence makes a new Variant. The owner: "Yes".
  - Question type: `noul`. `score` may come later as another Variant. The
    owner: "noul now score eventauly later".
  - Ties: Jev rounds P(yes) to two decimals. For every reranked Variant,
    ties keep the First stage order, not the document ID order. The owner:
    "yes good idea". `ir_measures` sorts a Run again by score and document
    ID, so the rule must change the scores in the Run, not only their order.
    The Call log keeps the raw scores.
  - Failures: a refusal, a missing answer or an answer of another type fails
    the attempt. The seam retries it like a 429, up to 3 times, and then the
    `rerank` command stops. The owner: "yes".
  - Provider: TypeSafe only, with fallbacks off. If the response names
    another provider, the `rerank` command stops. The owner: "yep".
  - Usage: the Call log adds `total_tokens` as input plus output tokens, and
    a new optional field `cached_tokens`. Old Call logs read it as `null`.
    The owner: "yes".
  - Scope: build and test on the Development subset, then do one run on the
    97 judged Queries. Repeated runs stay in #15 (Significance and noise),
    and the warm-up stays in #14 (Latency). The owner: "yeah we can compare
    just to know".
  - Assumed and approved: the model ID is pinned to `typesafe/jev-1.14`; no
    long-context header is sent; the timeout is 60 s; the SDK retries are
    off, as for Cohere; the cassettes are one real request and hand-built
    responses for a 429, a refusal, another provider and a missing answer.
    The owner: "All approved" (2026-12-14).

## Research items

Research items are GitHub issues. Each one ends in a note in `research/`. A
note lists facts and options. The owner chooses in #5 (Define the MVP).

## Terms

The project terms are in `GLOSSARY.md`.

## Rules

- Write the hypothesis and the predicted numbers of an experiment before you
  run it.
- The tool can run on any local content. Keep all data in `local/`:
  downloaded datasets, non-public content, and the results and indexes built
  from non-public content. Git ignores this folder.
- Record each dataset, its source and its license.
- Run Python only through uv. For a one-off script, use
  `uv run --with <package>`.
- Do not commit API keys.
- Keep the project free of ties to any employer: no company or brand names.

## Agent skills

### Issue tracker

Issues live in the GitHub Issues of this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

The default labels: needs-triage, needs-info, ready-for-agent, ready-for-human
and wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout. See `docs/agents/domain.md`.
