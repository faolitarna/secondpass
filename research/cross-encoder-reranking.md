# Cross-encoder reranking

Issue #6 (Research: bi-encoders, cross-encoders and the second pass). This
note introduces the concepts and terms of cross-encoder reranking, and shows
them on real SciFact data. It gives background for rerankers 1 and 2 in #5
(Define the MVP).

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. "Measured"
marks a number from a script that this research ran on SciFact on
2026-12-08. Source [10] lists the setup. The scripts are not in this repo.
"Computed" marks a number that this research computed from other numbers.
"Inference" marks a conclusion that no source states.

## Terms

`research/bm25-scoring.md` explains BM25. `research/measuring-rerankers.md`
defines Recall@k, nDCG@10 and MRR@10. The AGENTS.md of this repo defines
query, document, candidate, first stage, reranker and arm. This note adds:

- **Second stage**: the step where a reranker reorders the candidates of the
  first stage. The issue of this note calls it the second pass.
- **Token**: one piece of text that a neural model reads. The cross-encoder
  cuts text with WordPiece, the tokenizer of BERT (see "Transformer"), which
  has "a 30,000 token vocabulary" [1]. WordPiece cuts a rare
  word into known pieces, and a piece that continues a word starts with `##`.
  In query 1 below, "biomaterials" becomes `bio ##mate ##rial ##s`
  (measured). The BM25 tokenizer keeps "biomaterials" as one term (measured).
- **Logit**: the raw score that the last layer of a model gives. It can be
  any real number, and a higher logit means "more relevant". The docs say:
  "MS Marco models return logits rather than scores between 0 and 1" [8]. A
  sigmoid maps a logit to the range 0 to 1, and "this does not affect the
  ranking" [8].

## Word gap of BM25

The data is SciFact from BEIR, through Hugging Face `BeIR/scifact` [10].
SciFact queries are scientific claims, and its documents are paper abstracts.
In this note, the document text is the title and the abstract. BM25 scores a
document by the query terms that the document contains. So BM25 cannot find a
document that uses other words.

Query 1 shows this. The query is "0-dimensional biomaterials show inductive
properties." Its only relevant document is 31715818, "New opportunities: the
use of nanotechnologies to manipulate and track stem cells" [10]. BM25
matches no query term in the document. The document has score 0 and rank
4,544 of 5,183 (measured). The query and the document use different words for
related ideas (inference).

The models in the next sections do not depend on shared words (inference).
They read the text with a transformer.

## Transformer

**Transformer.** A transformer is a neural network that reads a sequence of
tokens. It gives one vector for each token. It works in layers, and each
layer updates every vector with information from the other tokens [2]. BERT
is a transformer from 2018 [1]. The cross-encoder in this note uses the BERT
architecture [6].

**Attention.** Attention is the step in each layer that lets a token take
information from other tokens. For each token, the model computes a weight
for every token in the sequence. The new vector of the token is "a weighted
sum" of the vectors of all tokens [2]. In BERT, attention goes in both
directions, so every token can use every other token [1].

For an illustration, take query 36 and document 11705328 as one input of a
cross-encoder (see "Example: query 36"). The query token
"homocysteine" can take information from the same word in the document, and
from the words near it. The weights decide how much each token gives. This
illustration is not a measurement.

**`[CLS]` and `[SEP]`.** These are special tokens. `[CLS]` is the first token
of every input, and its final vector "is used as the aggregate sequence
representation for classification tasks" [1]. `[SEP]` separates two texts in
one input [1]. A segment marker on each token tells the model which text the
token belongs to [1].

**Input limit.** The input limit is the most tokens that a model reads in one
pass. BERT learns one position vector for each position, up to 512 [1]. Model
files show the limit as `max_position_embeddings` [6]. sentence-transformers
6.3.0 calls the limit `max_seq_length` for both model types. It warns that
the older name `max_length` is deprecated (measured).

## Bi-encoder and cross-encoder

Both model types use a transformer. They differ in what the transformer reads
in one pass.

**Bi-encoder.** A bi-encoder runs the transformer on each text alone. It then
pools the token vectors into one embedding. Sentence-BERT pools by the mean of
the token vectors by default [3]. A bi-encoder compares a query and a document
by the cosine similarity of their embeddings [3]. The documents do not
depend on the query, so it can embed all documents before any query arrives
(inference). In this note, the bi-encoder is `all-MiniLM-L6-v2` [10].

**Cross-encoder.** A cross-encoder reads the query and the document together
as one input: `[CLS] query [SEP] document [SEP]` [4]. It gives one relevance
score for the pair. It gives no embedding [9]. So it must run once for each
query–candidate pair at search time (inference). In this note, the
cross-encoder is `ms-marco-MiniLM-L6-v2`, which "was trained on the MS Marco
Passage Ranking task" [6].

**Accuracy.** The docs say that a cross-encoder "generally provides superior
performance" than a bi-encoder [8]. A cross-encoder can "perform attention
across the query and the document" [7], so every query token can use every
document token. A bi-encoder compresses each text into one vector before the
two texts meet (inference). The published evidence is mixed: on a
sentence-similarity benchmark, the cross-encoder did not win in every
setting [3].

**The input of the cross-encoder.** For query 1, the input starts like this
(measured):

```
[CLS] 0 - dimensional bio ##mate ##rial ##s show ind ##uc ##tive properties . [SEP] new opportunities : the use of nano ##tech ##no ##logies …
```

The tokens up to the first `[SEP]` have segment 0, and the document tokens
have segment 1. The whole pair has 163 tokens, so it fits in the input limit
(measured).

**Query 1 again.** For the relevant document of query 1, the bi-encoder gives
a cosine of 0.292, and the cross-encoder gives a logit of −11.13 (measured).
Both models score the pair low, so in this case the gap is not only about
words (inference).

## Two stages

**Retrieve and rerank.** A fast first stage finds "e.g. 100 possible hits",
and a cross-encoder reorders them [7]. The sentence-transformers docs name
the reason: cross-encoders "perform attention across the query and the
document", but "scoring thousands or millions of (query, document)-pairs
would be rather slow" [7]. In this project, the first stage is BM25.

**Cost.** A cross-encoder needs one model run for each query–candidate pair.
The model card gives 1,800 documents per second on a V100 GPU [6]. It does
not state the document length.

On the M1 Pro, the cross-encoder scored the 100 real candidates of query 36
in 0.445 s, which is 225 pairs per second (measured). The median pair had 412
tokens. An earlier test with invented pairs of at most 37 tokens reached
about 1,630 pairs per second on the same machine (measured on 2026-12-06).
So the real pairs were about 7 times slower than the short pairs (computed).
The source of the difference is the input length (inference).

The table compares the top 100 with the whole collection, at 225 pairs per
second (computed).

| Scope | One query | All 300 test queries |
|---|---|---|
| BM25 top 100 | 0.45 s | 2.2 min |
| All 5,183 documents | 23 s | 1.9 h |

The whole collection is 52 times the work of the top 100 (computed). SciFact
is small. The docs call the scoring of millions of pairs "rather slow" [7].
Sentence-BERT gives one case: to find the most similar pair in 10,000
sentences, BERT needs "about 50 million inference computations (~65 hours)"
[3].

**The ceiling.** The second stage only reorders the BM25 top 100. So a
document that BM25 misses never reaches the cross-encoder. The relevant
document of query 1 is such a case. On the SciFact test set, BM25 has a mean
Recall@100 of 0.913, and 25 of 300 queries have no relevant document in the
top 100 (measured). No reranker can fix these 25 queries.

## Example: query 36

This research chose query 36 by a fixed rule. It is the test query with the
lowest id whose best relevant document has a BM25 rank between 5 and 100. The
query
is "A deficiency of vitamin B12 increases blood levels of homocysteine." It
has two relevant documents [10]. The table shows their ranks among the BM25
top 100 (measured).

| Document | BM25 | Bi-encoder | Cross-encoder |
|---|---|---|---|
| 11705328, "Randomized trial of folic acid supplementation and serum homocysteine levels." | 6 | 3 | 7 |
| 5152028, "Folic acid improves endothelial function in coronary artery disease …" | 33 | 9 | 9 |

The cross-encoder moves the second document from rank 33 to rank 9. It moves
the first document from rank 6 to rank 7. The bi-encoder ranks 11705328
higher than both other methods, and ties with the cross-encoder on 5152028.
For 11705328, the bi-encoder gives a cosine of 0.648, and the cross-encoder
gives a logit of 0.283 (measured). Six other documents rank above it after
the cross-encoder. The top five are about homocysteine, with logits from 2.29
to 3.75 (measured).

So one relevant document moves up, and the other moves down. One query
cannot show whether a reranker helps. Compare the arms with metrics over all
queries, not with single examples.

## Long documents

**The limit in SciFact.** Truncation is the removal of the tokens past the
input limit. The SciFact documents have a median of 314 tokens and a maximum
of 1,937 tokens (measured). Take a query of median length. Then 563 of 5,183
documents (10.9%) exceed 512 tokens (measured). For these documents,
truncation removes a median of 68 tokens (measured). For the bi-encoder,
3,681 documents (71%) exceed its limit of 256 tokens (measured).

**What truncation does.** sentence-transformers cuts the input: "Longer
sequences will be truncated" [7]. The code uses the `longest_first`
strategy [7]. This strategy removes "a token from the longest sequence in the
pair until the proper length is reached" [11]. The document is usually the
longer part. So the document loses the tokens at its end (measured on
2026-12-06). sentence-transformers gives no warning when it cuts (measured on
2026-12-06).

**Workarounds.**

- **Passages.** Dai and Callan "split a document into overlapping passages",
  and score each passage alone [5]. The document score is the score of the
  first passage (FirstP), of the best passage (MaxP) or the sum of all
  passages (SumP) [5]. No method won on every dataset [5].
- **A cut query.** Nogueira and Cho cut the query to at most 64 tokens, so the
  document keeps most of the input [4].
- **A longer limit.** Some newer rerankers accept more tokens. For example,
  the model card of `gte-reranker-modernbert-base` states "Max Input Length:
  8192 tokens" [12]. Attention costs more for longer inputs [2].

## Open questions

### For #5 (Define the MVP)

- **BM25 sets the ceiling.** 25 of 300 SciFact test queries have no relevant
  document in the BM25 top 100, and no reranker can fix them ("Two stages").
- **One query proves nothing.** Compare the arms with metrics over all
  queries ("Example: query 36").
- **Long documents are cut.** 10.9% of SciFact documents exceed the limit of
  the cross-encoder, and 71% exceed the limit of the bi-encoder. The run
  record must hold the input limit of each arm ("Long documents").
- **The local reranker is cheap.** A full test run of 300 queries takes about
  2 minutes on the M1 Pro (computed). So cost and latency matter mainly for
  the API rerankers (inference).
- **Scores are not comparable across models.** The cross-encoder gives a raw
  logit [8]. Each model has its own scale, so compare the rankings, not the
  scores (inference).

### Other open questions

- #7 (Research: a decision model as a relevance scorer) covers decision models
  used as scorers. It follows this note.
- This note does not measure how much truncation changes the scores of the
  563 long SciFact documents.
- This note does not show whether a cross-encoder trained on MS MARCO web
  questions suits SciFact claims. Query 36 alone cannot answer this.

## Sources

1. https://arxiv.org/html/1810.04805 : J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 2018. Section 3 (WordPiece, `[CLS]`, `[SEP]`, segments, bidirectional attention) and Appendix A.2 (sequence length 512).
2. https://arxiv.org/html/1706.03762 : A. Vaswani et al., "Attention Is All You Need", 2017. Section 3.2 ("weighted sum of the values") and Table 1 (cost per layer grows with the square of the length).
3. https://arxiv.org/html/1908.10084 : N. Reimers, I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", 2019. Introduction (65 hours), Section 3 (mean pooling) and Table 2 (STS benchmark).
4. https://arxiv.org/html/1901.04085 : R. Nogueira, K. Cho, "Passage Re-ranking with BERT", 2019. Section 2 (query as sentence A, passage as sentence B, query cut to 64 tokens).
5. https://arxiv.org/html/1905.09217 : Z. Dai, J. Callan, "Deeper Text Understanding for IR with Contextual Neural Language Modeling", SIGIR 2019. Passage method and Table 2.
6. https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 : model card (training on MS MARCO, "Docs / Sec", "Runtime was computed on a V100 GPU") and `config.json` (`max_position_embeddings` 512). Commit `233902d25c440f23af6f7d6e94d2946bac0bee0a`.
7. https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html : "Retrieve & Re-Rank". Also https://github.com/huggingface/sentence-transformers, main branch on 2026-12-06: `sentence_transformers/cross_encoder/model.py` (the `max_length` docstring, line 129) and `sentence_transformers/base/modules/transformer.py` (`"truncation": "longest_first"`, line 1305).
8. https://sbert.net/docs/cross_encoder/usage/usage.html : Cross-Encoder usage ("superior performance", "return logits rather than scores between 0 and 1").
9. https://sbert.net/examples/cross_encoder/applications/README.html : Cross-Encoder applications ("does not produce a sentence embedding").
10. SciFact through BEIR on Hugging Face: https://huggingface.co/datasets/BeIR/scifact (commit `b3b5335604bf5ee3c4447671af975ea25143d4f5`) and https://huggingface.co/datasets/BeIR/scifact-qrels (commit `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029`). Licences: `research/candidate-datasets.md`. Setup of the measured runs: Apple M1 Pro, `mps` device, Python 3.12.16, torch 2.15.0, transformers 5.27.0 (5.26.0 for the runs on 2026-12-06), sentence-transformers 6.3.0, bm25s 0.3.17, PyStemmer 3.1.0, datasets 5.2.0, and `sentence-transformers/all-MiniLM-L6-v2` at commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. First stage: bm25s with its defaults (Lucene variant, k1 = 1.5, b = 0.75), English stopwords and English stemming.
11. https://huggingface.co/docs/transformers/main/en/pad_truncation : "Padding and truncation", the `longest_first` strategy.
12. https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base : model card ("Max Input Length: 8192 tokens").
