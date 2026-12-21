# Stack

Issue #3 (Research: stack). This note lists the options for each part of the
pipeline. Each option has its current version, setup cost and license. No
tool is chosen. #5 (Define the MVP) makes the choice.

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. "Computed"
marks a number that this research computed from sourced numbers. "Inference"
marks a conclusion that no source states. "Test run" marks a result of an
install test on a laptop (macOS, arm64, uv, Python 3.13.5) on 2026-11-30 [15],
or of a library test on the same laptop on 2026-12-05 [69].
All other facts were read on 2026-12-05.

## Terms

The Terms section of `research/measuring-rerankers.md` defines BM25, first
stage, candidate set, qrels and run. This note adds:

- **k1**: the BM25 parameter that sets how fast repeated matches of a word
  stop adding to the score.
- **b**: the BM25 parameter that sets how much a long document is penalized.
- **Tokenizer**: the step that turns text into the words that BM25 counts. It
  can lowercase, remove stopwords and stem.
- **Stopword**: a very common word on a fixed list, such as "the" or "in",
  that a tokenizer can remove.
- **Stemming**: cutting a word down to a shared root, so that "running" and
  "runs" both become "run".
- **Prebuilt index**: a BM25 index that a project publishes for download.
- **Cross-encoder**: a reranker model that reads the query and one candidate
  together and returns one score.
- **Wheel**: a prebuilt Python package for one platform. With a wheel, the
  install compiles nothing.
- **Max input**: the most tokens that a model or endpoint accepts in one
  input.
- **Segment**: a time span of a video that the search can return.
- **Clip**: a 2-second segment, the unit of the QVHighlights labels.
- **Caption**: a text description of a segment, made by a model.
- **MPS**: the PyTorch back end for the GPU of Apple Silicon.

## BM25

| Tool | Version, date | Setup | License |
|---|---|---|---|
| Pyserini | 2.5.0, 2026-11-30 [1] | Needs Java 21. The README says it is built on Python 3.12 and newer versions "might work" [5]. The install also installs torch 2.9 or later, transformers 5.x and onnxruntime [1]. Not installed in the test run, because the laptop has no Java [15]. | Apache-2.0 [2] |
| bm25s | 0.3.17, 2026-11-27 [1] | `pip install bm25s`. It needs NumPy and SciPy. Stemming needs PyStemmer [8]. Installed and imported in the test run [15]. | MIT [2] |
| rank_bm25 | 0.2.2, 2022-02-16 [1] | `pip install rank_bm25`. It is pure Python. Installed and imported in the test run [15]. | Apache-2.0 [2] |
| tantivy-py | 0.27.0, 2026-10-22 [1] | `pip install tantivy`. A wheel exists for macOS arm64 [1]. Installed and imported in the test run [15]. | MIT [2] |

- Two more tools do not install on this laptop. retriv 0.2.3 (2023-08-24)
  failed to build on Python 3.13 in the test run [1][15]. pyterrier_pisa
  0.4.9 has wheels for Linux x86_64 only [1].
- `research/bm25-scoring.md` gives the default k1, b and tokenizer of each
  tool.

### MS MARCO on a laptop

- No published indexing number comes from a laptop or from Apple Silicon.
- Pyserini: indexing the 8,841,823 MS MARCO passages takes "a couple of
  minutes" on a modern desktop with an SSD, with 9 threads. It needs more than
  8 GB RAM and more than 15 GB free disk [13]. A prebuilt index is a 2.17 GB
  download and avoids indexing [14].
- bm25s indexes 7,480.71 documents per second on one core of a Xeon server
  with 30 GB RAM [12]. For MS MARCO that is about 20 minutes (computed).
- rank_bm25 answers 0.07 queries per second on MS MARCO [12]. The 43 judged
  TREC DL 2019 queries would take about 10 minutes (computed).

## Dataset loaders

| Loader | Version, date | Setup | What it returns | License |
|---|---|---|---|---|
| ir_datasets | 0.6.3, 2026-07-18 [1] | `pip install ir-datasets`. Installed and imported in the test run [15]. | Documents, queries and qrels as named tuples [16]. | Apache-2.0 on GitHub [2]. The PyPI entry says MIT [1]. Each dataset keeps its own terms. |
| Hugging Face `datasets` | 5.2.0, 2026-11-09 [1] | `pip install datasets`. Since 4.0.0, loading scripts do not run [17]. | Parquet files from a dataset repo. | Apache-2.0 [1] |
| beir | 2.2.0, 2025-06-04 [1] | `pip install beir`. It lists Python 3.9 to 3.12 [19]. The install on 3.13 worked and installed torch. The test run did not import it [15]. | `GenericDataLoader(...).load(split="test")` returns the corpus, queries and qrels [20]. | Apache-2.0 [2] |
| QVHighlights files | Commit of 2026-03-09 [23] | Plain JSON-lines files in the `moment_detr` repo. No loader package. | One record per query: `qid`, `query`, `duration`, `vid`, `relevant_windows`, `relevant_clip_ids`, `saliency_scores` [24]. | Annotations CC BY-NC-SA 4.0, code MIT [21] |

- The `BeIR/<name>` repos on Hugging Face hold the corpus and the queries.
  The qrels are in separate repos, `BeIR/<name>-qrels`. Both carry the tag
  cc-by-sa-4.0 [18].
- The QVHighlights test labels are public. The authors added
  `highlight_test_with_gt.jsonl` on 2026-03-09, after the CodaLab server shut
  down [23]. It holds 1,542 test queries with labels (computed from [24]). The
  data README still says that the test labels are not included [22].

### Coverage of the text datasets

| Dataset | ir_datasets | `BeIR/<name>` | beir |
|---|---|---|---|
| TREC DL 2019 | `msmarco-passage/trec-dl-2019/judged`: 43 of 200 queries have qrels [16] | `BeIR/msmarco`, split `test` (inference: DL 2019) | `msmarco`, split `test` (inference: DL 2019) |
| TREC DL 2020 | `msmarco-passage/trec-dl-2020/judged`: 54 of 200 queries have qrels [16] | No | No |
| SciFact | `beir/scifact/test` | `BeIR/scifact` [18] | `scifact` [20] |
| NFCorpus | `beir/nfcorpus/test` | `BeIR/nfcorpus` [18] | `nfcorpus` [20] |
| FiQA-2018 | `beir/fiqa/test` | `BeIR/fiqa` [18] | `fiqa` [20] |
| TREC-COVID | `beir/trec-covid` | `BeIR/trec-covid` [18] | `trec-covid` [20] |
| ArguAna | `beir/arguana` | `BeIR/arguana` [18] | `arguana` [20] |
| Touché-2020 v2 | `beir/webis-touche2020/v2` | `BeIR/webis-touche2020` [18] | `webis-touche2020` [20] |

- The ir_datasets ids for the BEIR sets come from its BEIR page [59].
- ir_datasets lists the official TREC DL measures: nDCG@10, RR(rel=2) and
  AP(rel=2) [16].

### Coverage of the caption and moment datasets

None of these is in ir_datasets or in a `BeIR` repo [59][18]. The licenses
are in the Licenses section of `research/candidate-datasets.md`.

| Dataset | Where to get it | Test labels |
|---|---|---|
| VATEX | `mteb/VATEX_test_1k` on Hugging Face, Parquet, a third-party copy [57] | A `caption` field in the `test` split [57] |
| MSR-VTT | `friedrichor/MSR-VTT` on Hugging Face: JSON files and a video zip, a third-party copy [57] | `msrvtt_test_1k.json`. It has 1,000 rows with one caption per video [57]. So it does not fit a test that matches one caption against the other 19 captions of the same video. |
| MSVD | `friedrichor/MSVD` on Hugging Face: JSON files and a video zip, a third-party copy [57] | `msvd_test.json` |
| COCO Captions | `yerevann/coco-karpathy` on Hugging Face, Parquet, a third-party copy [57] | A `sentences` field in the `test` split [57] |
| Flickr30k | `nlphuji/flickr30k` on Hugging Face. It needs a loading script, which `datasets` 4.0 and later does not run [17][57]. | In the CSV file |
| ECCV Caption | The `eccv-caption` package on PyPI, version 0.1.0 [1] | Not checked |
| TVC | JSON-lines files in the `TVCaption` repo [58] | Not in the public test file [58]. A val file, `tvc_val_release.jsonl`, exists [58]. |
| TVR | JSON-lines files in the `TVRetrieval` repo [58] | Not in the public test file [58]. A val file, `tvr_val_release.jsonl`, exists [58]. |
| DiDeMo | JSON files in the `LocalizingMoments` repo [58] | `test_data.json` |
| ActivityNet Captions | A zip file on the official page, 2.7 MB [60] | Not checked |
| QVHighlights | See the next section. | Public since 2026-03-09 |

- "Third-party copy" means that the dataset owners did not publish it. Its
  content can differ from the original.

## Local cross-encoder rerankers

### Libraries

| Library | Version, date | Setup | Uses the Apple GPU (MPS) | License |
|---|---|---|---|---|
| sentence-transformers (`CrossEncoder`) | 6.3.0, 2026-11-11 [1] | `pip install sentence-transformers`. It installs torch and transformers. | Yes, it picks `mps` when available [26]. | Apache-2.0 [2] |
| FlagEmbedding (`FlagReranker`) | 1.4.2, 2026-08-24 [1] | `pip install FlagEmbedding`. It installs torch, transformers and more. | Yes. The order is cuda, npu, musa, mps, cpu [27]. | MIT [2] |
| rerankers | 0.10.0, 2025-05-22 [1] | `pip install rerankers`. Back ends are extras, for example `rerankers[transformers]` [28]. | Yes, unless `no_mps` is set [28]. | Apache-2.0 [2] |
| mxbai-rerank | 0.1.6, 2025-06-02 [1] | `pip install mxbai-rerank`. It is for the mxbai v2 models only. | No. Its device detection returns cuda or cpu [29]. On a Mac it runs on the CPU unless you pass a device. This research did not test `device="mps"`. | Apache-2.0 [2] |

### Local reranker models

"Max input" is `max_position_embeddings` from the model's `config.json`.
"Download" is the size of the safetensors weights. The weights need at least
that much memory when loaded (inference).

| Model | Parameters | Max input, tokens | Download | License |
|---|---|---|---|---|
| cross-encoder/ms-marco-MiniLM-L6-v2 | 22.7M | 512 | 91 MB | Apache-2.0 |
| cross-encoder/ms-marco-MiniLM-L12-v2 | 33.4M | 512 | 134 MB | Apache-2.0 |
| mixedbread-ai/mxbai-rerank-xsmall-v1 | 70.8M | 512 | 142 MB | Apache-2.0 |
| hindsight-ai/hs-rerank-1 | 114M | 8,192 | 228 MB | MIT |
| Alibaba-NLP/gte-reranker-modernbert-base | 150M | 8,192 | 598 MB | Apache-2.0 |
| mixedbread-ai/mxbai-rerank-base-v1 | 184M | 512 | 369 MB | Apache-2.0 |
| BAAI/bge-reranker-base | 278M | 514 | 1.11 GB | MIT |
| jinaai/jina-reranker-v2-base-multilingual | 278M | 1,026 | 557 MB | CC-BY-NC-4.0 |
| mixedbread-ai/mxbai-rerank-base-v2 | 494M | 32,768 | 988 MB | Apache-2.0 |
| BAAI/bge-reranker-v2-m3 | 568M | 8,194 | 2.27 GB | Apache-2.0 |
| Qwen/Qwen3-Reranker-0.6B | 596M | 40,960 | 1.19 GB | Apache-2.0 |
| jinaai/jina-reranker-v3 | 597M | 131,072 | 1.19 GB | CC-BY-NC-4.0 |
| jinaai/jina-reranker-v3.5 | 597M | 131,072 | 1.19 GB | CC-BY-NC-4.0 |
| nvidia/llama-nemotron-rerank-1b-v2 | 1.24B | 131,072 | 2.47 GB | OpenMDW-1.1, with the Llama 3.2 license [32] |
| mixedbread-ai/mxbai-rerank-large-v2 | 1.54B | 32,768 | 3.09 GB | Apache-2.0 |
| Qwen/Qwen3-Reranker-4B | 4.02B | 40,960 | 8.04 GB | Apache-2.0 |
| Qwen/Qwen3-Reranker-8B | 8.19B | 40,960 | 16.38 GB | Apache-2.0 |

All values come from the Hugging Face API and the config files [30], except
where the row cites another source.

- Some model cards state a lower limit than the config. The Qwen3-Reranker
  card says 32k [31]. The Nemotron card says 8,192 tokens [32].
- jina-reranker-v3 takes up to 64 documents in one pass [33]. So 100
  candidates need two passes (inference).
- The Jina models are non-commercial (CC-BY-NC-4.0).
- Published speeds come from data-center GPUs only. MiniLM-L6 scores 1,800
  documents per second on a V100 [52]. That is about 0.06 s for 100 candidates
  (computed). mxbai-rerank-base-v2 has a latency of 0.67 s and
  mxbai-rerank-large-v2 of 0.89 s on an A100. The card does not state the
  number of documents [53].
- No primary source gives a speed on Apple Silicon or on a CPU for any of
  these models.

## OpenRouter rerank endpoint

Setup: an OpenRouter account, an API key and prepaid credits [36]. A card
purchase of credits adds a fee of 5.5%, at least $0.80. The minimum applies
to purchases under $14.55 (computed). OpenRouter says it
adds no markup to provider prices [36].

`POST https://openrouter.ai/api/v1/rerank` [34]:

| Request field | Required | Note |
|---|---|---|
| `model` | Yes | For example `cohere/rerank-v3.5`. |
| `query` | Yes | A string. |
| `documents` | Yes | At least one item. The spec sets no maximum. An item is a string, or an object with `text` or `image`. |
| `top_n` | No | The number of results to return. |
| `provider` | No | Routing preferences. |

The response holds `results` and `usage` [34]. Each result has `index` (the
position in the input list), `relevance_score` and `document`. The `usage`
object has `search_units`, `total_tokens` and `cost`.

The providers set their own limits:

- Cohere recommends at most 1,000 documents per request. It cuts each
  document to `max_tokens_per_doc`, 4,096 tokens by default [54].
- Voyage, which serves the `mongodb/*` models, accepts at most 1,000
  documents per request. For rerank-2.5 the total is at most 600K tokens
  [55].
- Cohere bills a search unit: one query with up to 100 documents. A document
  over 500 tokens, query included, is split into chunks, and each chunk
  counts as one document [56]. So 100 long candidates can cost more than one
  search unit (inference). The `usage.search_units` field in the response
  shows how many units a request used [34].
- This research did not verify whether OpenRouter passes these limits
  through, whether it charges Cohere models per search unit, or how
  per-token models count the query.

The catalog lists 13 rerank models [35]:

| Model | Price | Max input, tokens |
|---|---|---|
| `amazon/rerank-v1` | $0.001 per request | 512 |
| `cohere/rerank-v3.5` | $0.002 per request | 4,096 |
| `cohere/rerank-4-fast` | $0.0022 per request | 32,768 |
| `cohere/rerank-4-pro` | $0.00275 per request | 32,768 |
| `cohere/rerank-5-fast` | $0.02 per million tokens | 32,768 |
| `cohere/rerank-5-pro` | $0.05 per million tokens | 32,768 |
| `mongodb/rerank-2.5-lite` | $0.02 per million tokens | 32,000 |
| `mongodb/rerank-2.5` | $0.05 per million tokens | 32,000 |
| `mongodb/rerank-3-lite` | $0.02 per million tokens | 32,000 |
| `mongodb/rerank-3` | $0.05 per million tokens | 32,000 |
| `qwen/qwen3-reranker-0.6b` | $0.20 per million tokens | 32,768 |
| `qwen/qwen3-reranker-8b` | $0.20 per million tokens | 40,960 |
| `nvidia/nemotron-3.5-rerank-8b:free` | No price | 32,768 |

One run of 43 queries with 100 candidates costs $0.043 to $0.118 with the
per-request models. With 80-token passages it costs $0.008 to $0.077 with the
per-token models (computed; it assumes 10-token queries and counts the query
with each document).

- The catalog gives one price per model. A model with several providers can
  cost less at one of them (inference).
- OpenRouter sets no request cap for paid models [67]. This research did not
  find the upstream providers' rate limits or a latency for rerank.

### Python SDK

This research was done on 2026-12-13 for #12 (Cohere Variant). The facts come
from the source of the 1.3.285 wheel [73] and the API reference [74]. Nobody
made a live call.

- The latest version is 1.3.285, released on 2026-12-13 [72]. PyPI calls
  the SDK stable since 1.0. Speakeasy generates the code, and new versions
  come out several times a day. So a project must pin one version
  (inference).
- The call is `OpenRouter(api_key=...).rerank.rerank(model=..., query=...,
  documents=..., top_n=..., provider=..., retries=..., timeout_ms=...)`
  [73]. A JSON response gives a pydantic `CreateRerankResponseBody`.
- The response has `model` and `results`, and the optional fields `id`,
  `provider` and `usage` [73]. Each result has `index`, `relevance_score`
  and `document`. `index` is the position in the input list. The results
  are sorted by relevance [74].
- `usage.cost`, `usage.search_units` and `usage.total_tokens` are all
  optional [73]. The example response in the reference has no `cost` [74].
  The reference gives the unit of `cost` as credits. One credit is one USD
  (inference from [36]).
- The optional response field `provider` names the provider that served the
  request [73].
- The documents can be plain strings or objects with `text` [74]. The API
  of Cohere takes strings only [54].
- `top_n` is optional. The OpenRouter reference does not say what happens
  without it [74]. Without `top_n`, Cohere returns all results [54].
- The request has a `provider` object with `only`, `order` and
  `allow_fallbacks` [74]. This research did not test whether the rerank
  endpoint enforces it. `cohere/rerank-5-pro` has one provider, Cohere [75].
- The rerank schema of OpenRouter has no `max_tokens_per_doc`. So the
  default of Cohere, 4,096 tokens, applies (inference from [54]).
- For rerank v5.0, Cohere accepts up to 10,000 documents in one request
  [76].

The errors and retries of `rerank()` [73]:

- Each error status has its own exception, a subclass of `OpenRouterError`.
  Examples are `UnauthorizedResponseError` (401),
  `PaymentRequiredResponseError` (402), `TooManyRequestsResponseError`
  (429) and `ServiceUnavailableResponseError` (503). Other 4XX and 5XX
  statuses give `OpenRouterDefaultError`.
- An `OpenRouterError` carries `status_code`, `body` and `headers`. The
  `Retry-After` value is in `headers`.
- A timeout or a connection failure gives an `httpx` exception, not an
  `OpenRouterError`.
- Without a `retries` argument, `rerank()` retries 5XX statuses and
  connection errors with backoff. The first wait is 0.5 s, the longest wait
  is 60 s, and the total is at most 1 hour. It does not retry 429, 401 or
  402.
- `retries=RetryConfig("none", ...)` turns off the retries for one call.
- The SDK does not report the retries that it made. So a timer around the
  call measures all attempts together (inference).

## OpenRouter decisions endpoint

Setup: the same account, API key and credits as the rerank endpoint [36].

- `POST /api/alpha/decisions` asks a decision model typed questions about
  the content in `state`. It returns one typed answer for each question [37].
- The endpoint is in alpha. OpenRouter says the request shape may change
  [37].

| Field | Detail |
|---|---|
| `model` | Required. A model from the decisions catalog [38]. |
| `state` | Required. The content to evaluate: a string, or a JSON object or array. Images, audio and video go in as `image_url`, `input_audio` and `video_url` parts [37]. |
| `questions` | Required. A map from a name to a question. Each question has a `type`, and optional `instructions` and `criteria` [37][39]. |
| `noul` question | A true or false question. The answer has a number `noul` and an optional `confidence` [39]. |
| `choice` question | Its `criteria` name the choices. The answer has the `choice`, optional `probabilities` and an optional `confidence` [37][39]. |
| `score` question | Its `criteria` are an ordered list. The answer has a number `score`, `probabilities` and an optional `confidence` [39]. |
| `box` question | One bounding box on an image. Only TypeSafe Jev models serve it [39]. |
| Response | `answers` (a map by question name), `model`, `provider` and `usage` [39]. |
| `usage` | `input_tokens`, `output_tokens` and `cost` [39]. |

- Each provider sets which question types and media parts its models
  accept. A request that a model cannot serve fails with 400 before it is
  sent [37].
- An answer can be a refusal of its question. A refusal has no value. The
  other questions in the request can still have answers [39].
- For Jev models (TypeSafe's decision models), `noul` is the probability of
  yes, from 0 to 1 [65][66].
  This research did not check the range for other providers.
- All questions in a request are answered in parallel. They cannot see each
  other's answers [65]. The probabilities differ slightly from run to run
  [65].
- One measured run used `typesafe/jev-1.14`, with 7 questions per item. It
  used 609.9 input tokens per item and cost the list price. 400 requests took
  8.6 s with 8 parallel workers and no 429 errors [66].

The catalog lists 48 decision models from 18 providers [38]:

| Price | Models |
|---|---|
| No charge | 7, for example `perplexity/pplx-decider-v1.3:free` |
| Per request | 1: `parallel/decisions-fast`, $0.001 |
| Per million input tokens | 40, from $0.01 to $0.192. `openai/gpt-6-luna-decisions` costs $0.10. |

- No model charges for output tokens [38].
- One free decision model, `respan/span-01-lite`, has no `:free` suffix
  [38].
- Some models take only text. Others also take images, audio or video [38].
- Layout A puts one candidate in each question. Layout B puts the query and
  all 100 candidates in `state`. Layout A costs $0 to $0.083 per run of 43
  queries (computed, about 430,000 input tokens). If a provider bills `state`
  once for each question, layout B costs up to about $6.63 (computed). Both
  assume a 10-token query, 80-token passages and 20 instruction tokens per
  question.
- Jev bills `state` once for each request, so the $6.63 case above does not
  apply to Jev. A measured layout B request had
  about 12,000 to 14,000 input tokens and cost $0.51 to $0.58 per 1,000
  queries. Layout C sends one request for each candidate. The measurements,
  Jev's limits on request size and the choice for #13 (Jev Variant) are in
  `research/jev-request-layout.md`.
- OpenRouter limits models whose id ends in `:free` to 20 requests per
  minute and 50 per day, or 1,000 per day after 10 credits bought in total
  [67]. One run of 43 queries in layout A is 43 requests (computed).
- Paid models have no OpenRouter request cap. The upstream provider can
  return 429 [67]. This research found no maximum number of questions per
  request [37].

## Evaluation libraries

The Tools section of `research/measuring-rerankers.md` describes what each
library does.

| Tool | Version, date | Setup | License |
|---|---|---|---|
| trec_eval | Latest release `10.0-rc4`, 2026-12-02. `v10.0`, 2026-06-17, is marked as a pre-release [2]. | It is a C program that you build with `make`. The test run did not build it. | NIST license (GitHub shows no SPDX id) [2] |
| pytrec-eval-terrier | 0.5.11, 2026-10-16 [1] | A fork of pytrec_eval by the Terrier team [2]. Wheels exist for macOS and Python 3.10 to 3.15 [1]. Installed and imported in the test run [15]. | MIT [1] |
| pytrec_eval | 0.5, 2020-09-07 [1] | It has no wheel, so the install compiles C. The test run did not try it. | MIT [1] |
| ir_measures | 0.4.3, 2025-11-25 [1] | It is pure Python. It requires pytrec-eval-terrier. ranx, trectools and others are optional extras [1]. Installed and imported in the test run [15]. | Apache-2.0 [2] |
| ranx | 0.3.21, 2025-08-07 [1] | It is pure Python on numba. It requires 13 packages, among them pandas, scipy, seaborn and ir-datasets [1]. The test run imported it with a `SyntaxWarning` [15]. | MIT [2] |
| trectools | 0.0.50, 2024-08-24 [1] | It has no wheel. The test run did not try it. | BSD [1] |

- Four tools compute nDCG in ir_measures. pytrec_eval uses the grade as the
  gain, gdeval uses 2^grade − 1, and ranx can use either. trectools is also
  listed [68]. ir_measures tries pytrec_eval first [69]. In a test, it
  returned nDCG@3 = 0.659 for documents A, B, C with grades 3, 1, 0, ranked
  C, A, B. That value matches the grade as the gain (computed) [69].

## Text for video segments

QVHighlights segments have no text. The test set has 1,542 queries, 1,529
videos and 228,680 s of video. That is 114,340 2-s clips or 22,887 10-s
segments, counted per video and rounded up (computed from [24]).

The labeling unit is a 2-s clip. The first query's window, 70–110 s, has clip
ids 35 to 54 [24]. Videos are 120 to 150 s long, and 1,482 of them are 150 s
[24]. A 10-s segment covers 5 labeled clips, so its labels need a rule that
combines them (computed).

### Options

| Option | Tools | Setup |
|---|---|---|
| Vision model through OpenRouter | The catalog lists 94 models with video input. 4 of them are routers: model ids that pick another model for each request [41]. The cheapest are listed below the table. `anthropic/claude-haiku-5.5` takes text, images and files, not video [41]. Video goes to `/api/v1/responses` as an `input_video` part, as a URL or as base64. For Gemini on Google AI Studio, a video URL must be a YouTube link [42]. | The same OpenRouter account, API key and credits as the rerank endpoint. The costs are in the next section. |
| Local vision model | Qwen3-VL 2B / 4B / 8B Instruct: weight files of 4.26 / 8.88 / 17.53 GB. SmolVLM2-2.2B-Instruct: 8.99 GB. SmolVLM2-500M-Video-Instruct: 2.03 GB. Florence-2-large, which reads still images only: 1.55 GB. All are Apache-2.0 except Florence-2, which is MIT [30]. A repository can hold more. SmolVLM2-500M-Video holds 7.92 GB with its ONNX copies [30]. `mlx-vlm` 0.8.3 runs vision models on Apple Silicon [1][44]. | It costs no money. It needs the disk and memory listed. |
| Local speech-to-text | openai-whisper 20250625, faster-whisper 1.2.1, mlx-whisper 0.4.3 and whisper.cpp v1.9.6, all MIT [1][2]. whisper.cpp runs on the Apple GPU through Metal [45]. faster-whisper names NVIDIA GPUs for GPU use [46]. | It costs no money. |
| Speech-to-text through OpenRouter | The transcription endpoint takes base64 audio, a multipart file upload, or a URL that the provider downloads [63]. The catalog lists 33 transcription models [64]. It does not state the price unit for them, so this research computes no cost. | The same OpenRouter account, API key and credits. |
| Frame extraction | FFmpeg 9.1 [61] or PyAV 19.0.2 (BSD-3-Clause) [1]. An image API needs frames cut from the video. | It costs no money. |

The cheapest models with video input, in dollars per million input and
output tokens [41]:

- Two free NVIDIA models: `nvidia/nemotron-3.5-super-vl:free` and
  `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`.
- `qwen/qwen3.7-flash`: $0.03 and $0.13.
- `z-ai/glm-flash-latest`: $0.036 and $0.081.
- `qwen/qwen4-35b-a3b`: $0.06 and $0.36.

Models that also take audio include
`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `meta/muse-ember`
($0.10 input), `xiaomi/mimo-v2.6-flash` ($0.14) and
`qwen/qwen3.8-omni-flash` ($0.15). The two Gemini flash-lite models also take
audio. Gemini models newer than 3.5 flash-lite cost $0.75 or more per million
input tokens [41].

### Cost for the QVHighlights test set

This estimate replaces the rough estimate in the comment on #3 (Research:
stack). Assumptions:

- A frame is 640 × 360 px. For Haiku 5.5 that is ⌈640/28⌉ × ⌈360/28⌉ = 299
  tokens [40].
- The prompt is 100 tokens. A caption is 50 output tokens for a 2-s clip and
  80 for a 10-s segment.
- Haiku 5.5 costs $0.10 input and $0.50 output per million tokens [41].
- Gemini at low media resolution reads 1 frame per second at 66 tokens, and
  audio at 32 tokens per second [43]. `gemini-3.5-flash-lite` costs $0.30
  input and $2.50 output. `gemini-3.1-flash-lite` costs $0.25 input ($0.50
  for audio) and $1.50 output, per million tokens [41]. The Gemini rows leave
  out the metadata tokens.
- Only Google states how many tokens one second of video costs [43]. For
  other models, one test request per model must measure it.
- No thinking tokens.

| Model | Unit, frames each | Standard | Batch |
|---|---|---|---|
| Haiku 5.5 | 114,340 2-s clips, 1 frame | $7.42 | $3.71 |
| Haiku 5.5 | 22,887 10-s segments, 1 frame | $1.83 | $0.91 |
| Haiku 5.5 | 22,887 10-s segments, 5 frames | $4.57 | $2.28 |
| gemini-3.5-flash-lite, video with audio | 114,340 2-s captions | $24.45 | Not computed |
| gemini-3.5-flash-lite, video with audio | 22,887 10-s captions | $11.99 | Not computed |
| gemini-3.1-flash-lite, video with audio | 114,340 2-s captions | $18.87 | Not computed |
| gemini-3.1-flash-lite, video with audio | 22,887 10-s captions | $10.76 | Not computed |

- All costs are computed.
- At standard prices, captions cost $1.83 to $24.45 for the models in the
  table. Other video models are not computed.
- The `:batch` variant of each model costs half [41]. A batch takes text,
  public image URLs and, on Google AI Studio, YouTube URLs. Audio input and
  video other than YouTube need the normal API. A YouTube batch reserves the
  model's full input limit from the balance at submit [62].
- Base64 images in a batch work only for accounts on an allowlist. Other
  accounts must send public image URLs [62]. So the Haiku batch cells assume
  public frame URLs.
- Video other than YouTube goes in as base64, so the clip files must be on
  disk [42]. See "QVHighlights videos".
- The number of requests depends on the unit. The free models allow at most
  1,000 requests per day [67]:

  | Unit | Requests | Days at 1,000 per day (computed) |
  |---|---|---|
  | 2-s clip | 114,340 | 115 |
  | 10-s segment | 22,887 | 23 |
  | One request per video, for all its captions | 1,529 | 2 |

  This research did not verify that a model returns correct timed captions
  for a whole video in one request.
- The Gemini batch cells are not computed. Batch rejects audio input [62],
  and this research did not verify that a YouTube URL carries the audio.
- A QVHighlights video is a clip of a longer YouTube video. Its id has the
  form `{youtube_id}_{start}_{end}` [22]. A YouTube URL may send the whole
  video, so the Gemini rows can cost more than computed. This research did
  not find whether OpenRouter passes the clip start and end to Gemini.

## QVHighlights videos

- The val split also has labels: 1,550 queries on 1,519 videos [71].
- The data README links one archive of all raw videos,
  `qvhilights_videos.tar.gz` [22]. A HEAD request returned 143.7 GB, last
  modified 2023-02-12 [47].
- The main README offers pre-extracted features, 8 GB on Google Drive [21].
- A video id has the form `{youtube_id}_{start}_{end}`. The README gives a
  YouTube embed URL for each video [22].
- The annotations are CC BY-NC-SA 4.0 [21]. The paper says that the dataset
  is for research purposes only [48]. It also says that the authors use the
  YouTube videos "under the Fair Use" [48]. No source gives the video files a
  license of their own.
- The YouTube terms allow viewing content for personal, non-commercial use,
  and showing videos through the embeddable player. They forbid downloading
  content, except as YouTube authorizes or with prior written permission.
  They also forbid access by automated means, such as scrapers, except for
  public search engines or with prior written permission [49].
- A Hugging Face mirror, `ayushsdev/qvhighlights-videos`, is tagged
  cc-by-nc-sa-4.0. Its card says 25,124 videos. The API lists 12,565 files,
  145.17 GB in total [50]. The paper counts 10,148 videos [48]. This research
  did not resolve the difference. All 1,529 test videos are separate `.mp4`
  files in this mirror, 17.75 GB in total (computed from [24] and [50]). So
  the test videos can be fetched without the 143.7 GB archive.
- Other copies: `jwnt4/qvhighlights-test` holds the test videos as one
  17.58 GB `videos.tar.gz` file. `icecoming/qvhighlights` is gated.
  `gradguy/qvhilights` is 258.94 GB and tagged MIT. `Agatha7k/QVHighlights`
  holds the authors' archive in parts. The license tags differ, and none
  comes from the authors [50].

### Existing segment text

- The authors release speech-to-text captions for 5,406 train videos, as
  `data/subs_train.jsonl` (computed from [25]). It has 235,878 lines. Each
  line is one spoken sentence with its time window [25]. No such file exists
  for the val or test videos [23].
- "See, Rank, and Filter" releases `caption_features_internvl.tar.gz` for
  QVHighlights in `dbdms/SRF_captions` [51]. The name says "features", so it
  probably holds encoded features, not text (inference; not opened).
- `Viviannnyang/QVHighlights-caption-action-temporal-train` holds captions
  for train videos and has no license tag [50].
- `shaunmarvell/qvhighlights-1fps` holds 99,114 JPG frames at 1 frame per
  second, for train and val only. It is 5.5 GB and has no license tag [50].
- A Hugging Face search for "qvhighlights", "QVHighlights" and "qvh" returned
  30 datasets [70]. The 13 whose files this research listed hold videos,
  frames, features or train captions. None holds text for the test segments
  [50][70]. Missing evidence is not proof of absence.

## Open questions

### Answers for candidate-datasets.md

candidate-datasets.md asked: can BM25 index the 8.8M MS MARCO passages of
TREC DL on a laptop, and how long does it take?

- Published numbers do not settle the laptop question. They come from a
  desktop (Pyserini, minutes, more than 8 GB RAM, Java 21) and a server
  (bm25s, about 20 minutes on one core). See "MS MARCO on a laptop".
- A prebuilt Pyserini index (2.17 GB download) avoids indexing.
- A test run on the laptop would settle it.

### Answers for measuring-rerankers.md

1. Which rerankers accept 100 candidates in one request, and at what
   latency?
   - A local cross-encoder scores as many candidates as the code passes. The
     batch size is a setting (inference).
   - jina-reranker-v3 needs two passes for 100 candidates (inference from
     [33]).
   - The OpenRouter rerank spec sets no maximum [34]. Cohere recommends at
     most 1,000 documents, and Voyage accepts at most 1,000 [54][55].
   - This research found no maximum number of questions for the OpenRouter
     decisions endpoint [37].
   - Published speeds come from V100 and A100 GPUs only [52][53]. No source
     states a latency for 100 candidates on this laptop or through an API.
     Latency must be measured.
   - One measured run on the OpenRouter decisions endpoint: 400 requests
     with 7 questions each took 8.6 s with 8 parallel workers [66]. Requests
     with 100 candidates were not measured.
2. How is segment text made for QVHighlights, and at what cost? See "Text for
   video segments". At standard prices, captions for the test set cost $1.83
   to $24.45 for the models in its cost table, under the stated assumptions.
   Other video models are not computed. For video models outside Google,
   the cost per second of video must be measured with one test request per
   model.

### For #5 (Define the MVP)

- The repo required Python 3.13 or later and ran it through uv. No one chose
  this. Pyserini is built on 3.12, beir lists up to 3.12, and retriv failed
  on 3.13. Answered in #27: the repo requires Python 3.14 or later.
- The RAM of the Mac. It decides which local models fit.
- For the decisions endpoint: layout A (one question per candidate) or
  layout B (all candidates in `state`). Answered for Jev: layout B, in
  `research/jev-request-layout.md`.
- For QVHighlights: 2-s clips or 10-s segments, and the rule that combines 5
  clip labels.
- The test split or the val split, for QVHighlights and for TVR and TVC.
- The evaluation library: ir_measures alone, or with ranx for significance
  tests.
- Whether to download QVHighlights video files, given the facts in
  "QVHighlights videos".

### Unverified claims

- Any BM25 indexing time or RAM use on Apple Silicon.
- Whether Pyserini 2.5.0 installs and runs on Python 3.13.
- Whether `BeIR/msmarco` split `test` equals the 43 judged DL 2019 queries.
- Latency of any local reranker on Apple Silicon or a CPU.
- The upstream providers' rate limits and the latency for rerank.
- OpenRouter decisions endpoint: the maximum number of questions, which
  models accept `noul` and `score` questions, the `noul` range for providers
  other than TypeSafe, how question text counts as input tokens, whether
  `state` is billed once for each question, whether answers are rounded to 2
  decimals, whether `respan/span-01-lite` has the free-model cap, latency,
  and quality as a relevance scorer.
- Whether the ranx `SyntaxWarning` on Python 3.13 affects any result.
- How many tokens one second of video costs on models outside Google.
- Whether "audio" input in the catalog includes the sound of a video.
- Whether OpenRouter passes `media_resolution` to Gemini.
- The frame size of the QVHighlights videos.
- Caption quality for any model.
- Whether the account is on the batch allowlist for base64 images.
- Who uploaded the video mirrors, and with what rights.
- Whether OpenRouter passes the rerank provider limits through, and how it
  bills Cohere search units.
- Whether a model returns correct timed captions for a whole video in one
  request.
- Whether mxbai-rerank runs with `device="mps"`.
- Why the QVHighlights mirror card says 25,124 videos and the paper 10,148.
- What `caption_features_internvl.tar.gz` holds.
- Whether OpenRouter passes YouTube clip start and end times to Gemini.
- The price unit of the OpenRouter transcription models.
- Whether a YouTube URL in a batch carries the audio to Gemini.

## Sources

1. `https://pypi.org/pypi/<package>/json` for each package named in this
   note: version, upload date, Python requirement, license, wheels.
2. `https://api.github.com/repos/<owner>/<repo>` for each project named in
   this note: license; and `.../releases` for trec_eval.
3. Moved to `research/bm25-scoring.md`.
4. Moved to `research/bm25-scoring.md`.
5. https://raw.githubusercontent.com/castorini/pyserini/master/README.md : Python 3.12, Java 21.
6. Moved to `research/bm25-scoring.md`.
7. Moved to `research/bm25-scoring.md`.
8. https://raw.githubusercontent.com/xhluca/bm25s/main/README.md : install, PyStemmer.
9. Moved to `research/bm25-scoring.md`.
10. Moved to `research/bm25-scoring.md`.
11. Moved to `research/bm25-scoring.md`.
12. https://raw.githubusercontent.com/xhluca/bm25-benchmarks/main/README.md : hardware, indexing and query speed.
13. https://raw.githubusercontent.com/castorini/pyserini/master/docs/experiments-msmarco-passage.md : RAM, disk, indexing time.
14. https://raw.githubusercontent.com/castorini/prebuilt-indexes/main/lucene/msmarco-v1-passage-inverted.json : index size, document count.
15. Test run on the research laptop, 2026-11-30: `uv run --no-project --python 3.13 --with <package>` for ranx, ir-measures, pytrec-eval-terrier, bm25s, tantivy, ir-datasets, beir, rank-bm25 and retriv, then imports. beir was installed but not imported. retriv failed to install.
16. https://ir-datasets.com/msmarco-passage.html : TREC DL sets, judged subsets, official measures.
17. https://api.github.com/repos/huggingface/datasets/releases/tags/4.0.0 : loading scripts removed.
18. `https://huggingface.co/api/datasets/BeIR/<name>` and `.../BeIR/<name>-qrels` : files, license tag.
19. https://raw.githubusercontent.com/beir-cellar/beir/main/pyproject.toml : Python versions.
20. https://raw.githubusercontent.com/beir-cellar/beir/main/README.md : dataset names, loader code.
21. https://raw.githubusercontent.com/jayleicn/moment_detr/main/README.md and `.../data/LICENSE` : licenses, features, video link.
22. https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/README.md : video link, id format, test-label note.
23. https://api.github.com/repos/jayleicn/moment_detr/contents/data and `.../commits` : file list; commit "Release test GT files after codalab shutdown", 2026-03-09.
24. https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/highlight_test_with_gt.jsonl : fields, query, video and duration counts.
25. https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/subs_train.jsonl : video count.
26. https://raw.githubusercontent.com/huggingface/sentence-transformers/main/sentence_transformers/util/environment.py : MPS detection.
27. https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/abc/inference/AbsReranker.py : device order.
28. https://raw.githubusercontent.com/AnswerDotAI/rerankers/main/README.md and `.../rerankers/utils.py` : extras, device order.
29. https://raw.githubusercontent.com/mixedbread-ai/mxbai-rerank/main/mxbai_rerank/utils.py : device detection.
30. `https://huggingface.co/api/models/<id>?blobs=true` and `https://huggingface.co/<id>/resolve/main/config.json` for each model named in this note : parameters, weight size, license, `max_position_embeddings`.
31. https://huggingface.co/Qwen/Qwen3-Reranker-0.6B : context length 32k.
32. https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2 : 8,192 tokens, license.
33. https://huggingface.co/jinaai/jina-reranker-v3 : 64 documents per pass.
34. https://openrouter.ai/openapi.json : `/rerank` request and response.
35. https://openrouter.ai/api/v1/models?output_modalities=rerank : models, prices, context.
36. https://openrouter.ai/docs/faq.md : account, credits, purchase fee, no markup.
37. https://openrouter.ai/docs/client-sdks/python/sdks/decisions/README.md : endpoint, `state`, question types, provider support, alpha status.
38. https://openrouter.ai/api/v1/models?output_modalities=decisions : models, prices, input types.
39. `https://openrouter.ai/docs/client-sdks/python/components/<name>.md` for `questions`, `decisionsnoulquestion`, `decisionsscorequestion`, `decisionsboxquestion`, `decisionsresponse`, `decisionsresponseanswers`, `decisionsnoulanswer`, `decisionschoiceanswer`, `decisionsscoreanswer`, `decisionsrefusalanswer` and `decisionsresponseusage` : question and answer fields, usage.
40. https://platform.claude.com/docs/en/build-with-claude/vision.md : models, 28-pixel patch rule.
41. https://openrouter.ai/api/v1/models : input types and prices of `anthropic/claude-haiku-5.5`, `google/gemini-3.5-flash-lite`, `google/gemini-3.1-flash-lite` and their `:batch` variants, and the list of models with video input, with their input types, prices and dates.
42. https://openrouter.ai/docs/guides/overview/multimodal/videos.md : `input_video`, URL or base64, YouTube links only for Gemini on AI Studio.
43. https://aistudio.google.com/docs/video-understanding.md : YouTube URLs, frame and audio tokens.
44. https://github.com/Blaizzy/mlx-vlm : Apple Silicon vision models.
45. https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/README.md : Metal.
46. https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md : GPU requirements.
47. HEAD request on https://nlp.cs.unc.edu/data/jielei/qvh/qvhilights_videos.tar.gz : size and date.
48. https://arxiv.org/pdf/2107.09609 : QVHighlights paper, video count, research use, Fair Use.
49. https://www.youtube.com/t/terms : Permissions and Restrictions, effective 2023-12-15.
50. `https://huggingface.co/api/datasets/<id>?blobs=true` and the dataset card, for each Hugging Face dataset named in this note : files, sizes, license tags.
51. https://raw.githubusercontent.com/VisualAIKHU/SRF/main/README.md and https://huggingface.co/api/datasets/dbdms/SRF_captions : file names, license tag.
52. https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 : 1,800 documents per second, V100.
53. https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v2 and https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2 : latency on an A100.
54. https://docs.cohere.com/reference/rerank.md : 1,000-document recommendation, `max_tokens_per_doc`, documents as strings, all results without `top_n`.
55. https://docs.voyageai.com/reference/reranker-api.md : document and token limits.
56. https://cohere.com/pricing : search unit, 500-token chunks.
57. `https://huggingface.co/api/datasets/<id>?blobs=true` and `https://datasets-server.huggingface.co/info?dataset=<id>` for `mteb/VATEX_test_1k`, `friedrichor/MSR-VTT`, `friedrichor/MSVD`, `yerevann/coco-karpathy` and `nlphuji/flickr30k` : files, fields, splits.
58. `https://api.github.com/repos/<repo>/contents/data` for `jayleicn/TVCaption`, `jayleicn/TVRetrieval` and `LisaAnne/LocalizingMoments`, and the first record of `tvc_test_public_release.jsonl` and `tvr_test_public_release.jsonl` : files, test fields.
59. https://ir-datasets.com/beir.html and https://ir-datasets.com/index.html : `beir/*` ids, dataset families.
60. HEAD request on https://cs.stanford.edu/people/ranjaykrishna/densevid/captions.zip : size.
61. https://ffmpeg.org/download.html : FFmpeg 9.1.
62. https://openrouter.ai/docs/batch-quickstart.md : batch inputs, audio and video limits, YouTube reservation.
63. https://openrouter.ai/docs/client-sdks/python/sdks/stt/README.md : transcription inputs.
64. https://openrouter.ai/api/v1/models?output_modalities=transcription : transcription models.
65. https://openrouter.ai/docs/guides/community/jev-tutorial.md : `noul` range, parallel questions, run-to-run variation.
66. https://openrouter.ai/docs/cookbook/evaluate-and-optimize/jev-classification.md : measured tokens, cost and speed.
67. https://openrouter.ai/docs/api_reference/limits.md : free-model caps, 429 errors.
68. https://ir-measur.es/en/latest/measures.html : nDCG providers and their gain settings.
69. Test run on 2026-12-05: `uv run --no-project --python 3.13 --with ir-measures` (ir_measures 0.4.3) on a 3-document example; provider order.
70. `https://huggingface.co/api/datasets?search=<term>` for "qvhighlights", "QVHighlights" and "qvh", 2026-12-05 : dataset list.
71. https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/highlight_val_release.jsonl : val query and video counts.
72. https://pypi.org/pypi/openrouter/json : SDK version, date and stability.
73. The `openrouter` 1.3.285 wheel, read on 2026-12-13: `rerank.py`, `operations/creatererank.py`, `errors/` and `utils/retries.py`.
74. https://openrouter.ai/docs/api/api-reference/rerank/submit-a-rerank-request.md : document forms, `top_n`, result order, `index`, `provider`, cost in credits.
75. https://openrouter.ai/api/v1/models/cohere/rerank-5-pro/endpoints : the providers of `cohere/rerank-5-pro`.
76. https://docs.cohere.com/docs/reranking-best-practices : 10,000 documents for rerank v5.0.
