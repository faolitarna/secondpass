# BM25 scoring

Issue #4 (Research: how BM25 scores a document). This note explains how BM25
scores a document for a query, and how IDF, k1, b and the tokenizer change the
score. It feeds the choice of the BM25 tool and its tokenizer in #5 (Define the
MVP).

Status: reviewed.

Numbers in brackets, such as [3], point to the Sources section. "Computed"
marks a number that this research computed from a formula or from code.
"Inference" marks a conclusion that no source states. This research read all
sources on 2026-12-06. In this note, `log` is the natural logarithm.

## Terms

The Terms section of `research/stack.md` defines k1, b, tokenizer, stopword
and stemming. `research/measuring-rerankers.md` defines nDCG@10, MRR@10 and
cutoff. `research/candidate-datasets.md` describes BEIR and MS MARCO. This
note adds:

- **Term**: one word after the tokenizer, as the index stores it.
- **Term frequency (tf)**: the number of times a term occurs in one document.
- **Document frequency (df)**: the number of documents that contain a term.
- **N**: the number of documents in the collection.
- **IDF (inverse document frequency)**: a weight that is high for a rare term
  and low for a common term.
- **Document length (dl)**: the number of terms in one document.
- **Average document length (avgdl)**: the mean document length over the
  collection.
- **Saturation**: each new occurrence of a term adds less to the score than
  the occurrence before it.
- **Length normalization**: a correction that lowers the weight of term
  frequency in long documents.
- **Variant**: one published version of the BM25 formula. Variants differ in
  the IDF or in small parts of the term-frequency factor.
- **Porter** and **Snowball**: two common English stemming algorithms.
  Snowball English is a later revision of Porter.
- **The survey**: source [1], the review of BM25 by Robertson and Zaragoza.

## Formula

The survey calls this "the classic BM25 term-weighting and document-scoring
function" [1, section 3.4.5]:

```
weight(term, doc) = IDF(term) * tf / (tf + k1 * (1 - b + b * dl / avgdl))

score(query, doc) = sum of weight(term, doc) over the terms of the query
```

- The first factor, IDF, depends only on the term and the collection.
- The second factor depends on the term frequency and the length of the
  document. It is always between 0 and 1.
- A query term that is not in the document has tf = 0, so it adds 0.
- The survey states the formula without a part for repeated query terms.
- The original BM25 had such a part, with its own constant k3. The survey says
  that experiments found its saturation "unimportant" [1, section 3.5.1]. So a
  repeated query term can count as a second, separate term [1].

## IDF

Without relevance labels, the survey gives this IDF [1, section 3.1, eq. 3.3]:

```
IDF(term) = log((N - df + 0.5) / (df + 0.5))
```

The survey calls it "a close approximation to classical idf" [1]. This note
calls it "the survey's IDF".

- A term in few documents gets a high IDF. So a match on a rare term counts
  more than a match on a common term.
- When a term is in more than half of the documents, the fraction is below 1.
  Then the survey's IDF is negative, and a match lowers the score (inference,
  from the formula). The survey does not discuss this case.

The four tools from `research/stack.md` handle a negative IDF differently:

| Tool | IDF in the code | Negative IDF |
|---|---|---|
| Pyserini (Lucene) | `log(1 + (N - df + 0.5) / (df + 0.5))` [2] | Not possible. The 1 inside the log keeps the IDF above 0. |
| bm25s, variant `lucene` (default) | Same as Lucene [7] | Not possible. |
| bm25s, variant `robertson` | The survey's IDF. If the fraction is below 1, the code sets it to 1 [7]. | Set to 0. |
| rank_bm25 (`BM25Okapi`) | `log(N - df + 0.5) - log(df + 0.5)`, the survey's IDF [9] | Replaced by 0.25 × the average IDF of all terms [9]. |
| tantivy | Same as Lucene [10] | Not possible. |

- In rank_bm25, the average IDF includes the negative values. So in a
  collection where most terms are common, the replacement value can also be
  negative (inference, from the code [9]).

## k1 and b

**k1 sets the saturation.** The survey says: "for low k, the additional
contribution of a newly observed occurrence tails off very rapidly" [1,
section 3.4.4]. With a high k1, each new occurrence still adds a large part.

- However often a term occurs, its weight cannot be higher than its IDF. The
  survey calls this upper limit the saturation point [1, section 3.4.2].
- With k1 = 0, the second factor is 1 for every tf above 0. Then BM25 counts
  only whether a term is present (inference, from the formula).

**b sets the length normalization.** The survey says: "setting b = 1 will
perform full document-length normalisation, while b = 0 will switch
normalisation off" [1, section 3.4.5].

- The survey gives two reasons why a document is long. A verbose author uses
  more words for the same content. An author with a wide scope covers more
  content.
- Full normalization fits the first reason only. So BM25 uses a "soft"
  normalization between the two [1, section 3.4.5].
- The survey adds that the unit of length is not critical. Characters, words
  or unique terms give "very similar results" [1, section 3.4.5].

**Typical values.** The survey says that "values such as 0.5 < b < 0.8 and
1.2 < k1 < 2 are reasonably good in many circumstances". It adds that the
best values depend on the documents and the queries [1, section 3.5].

| Tool | Default k1 | Default b |
|---|---|---|
| Pyserini | 0.9 [4] | 0.4 [4] |
| bm25s | 1.5 [8] | 0.75 [8] |
| rank_bm25 | 1.5 [9] | 0.75 [9] |
| tantivy | 1.2 [10] | 0.75 [10] |

Both Pyserini defaults are below the survey's ranges. In tantivy, k1 and b
are constants in the code, not parameters [10].

**The (k1 + 1) factor.** Some versions of the formula multiply the second
factor by (k1 + 1). The survey says that this factor "is the same for all
terms, and therefore does not affect the ranking produced" [1, section
3.5.1]. It changes the size of the scores only.

## Example

This research computed the example by hand from the formulas above. It uses
one query term and three documents. Only the term frequency and the length
differ.

| Document | Length | tf of the query term |
|---|---|---|
| D1, short | 10 | 1 |
| D2, long | 40 | 3 |
| D3 | 10 | 0 |

So N = 3, df = 2 and avgdl = 20.

**IDF.** The term is in two of three documents.

- The survey's IDF is log(1.5 / 2.5) = −0.511 (computed).
- The Lucene IDF is log(1 + 1.5 / 2.5) = 0.470 (computed).

**Second factor.** The table shows the second factor of D1 and D2 (computed).

| k1 | b | D1, short | D2, long |
|---|---|---|---|
| 1.2 | 0.75 | 0.571 | 0.588 |
| 1.2 | 1.0 | 0.625 | 0.556 |
| 0.9 | 0.4 | 0.581 | 0.704 |
| 1.5 | 0.75 | 0.516 | 0.533 |

**Scores.** The score is the IDF multiplied by the second factor (computed).
D3 has tf = 0, so its score is 0 in every row.

| k1 | b | Lucene IDF: D1 | Lucene IDF: D2 | Lucene order | Survey's IDF: D1 | Survey's IDF: D2 | Survey's order |
|---|---|---|---|---|---|---|---|
| 1.2 | 0.75 | 0.269 | 0.276 | D2, D1, D3 | −0.292 | −0.300 | D3, D1, D2 |
| 1.2 | 1.0 | 0.294 | 0.261 | D1, D2, D3 | −0.319 | −0.284 | D3, D2, D1 |
| 0.9 | 0.4 | 0.273 | 0.331 | D2, D1, D3 | −0.297 | −0.360 | D3, D1, D2 |
| 1.5 | 0.75 | 0.243 | 0.251 | D2, D1, D3 | −0.264 | −0.272 | D3, D1, D2 |

- With the Lucene IDF, b changes the order. With b = 1, the factor of D2 falls
  from 0.588 to 0.556, and the factor of D1 rises from 0.571 to 0.625. So D1
  ranks first.
- With Pyserini's defaults (k1 = 0.9, b = 0.4), the length counts less. D2
  ranks first by the widest margin.
- With the survey's IDF, every order reverses. D3, which does not contain the
  query term, ranks first. This is the effect of a negative IDF.

## Formulas of the four tools

All four tools compute the same second factor, with or without (k1 + 1). They
differ in the IDF (see IDF), in how they store the document length, and in how
they count a repeated query term.

| Tool and version | (k1 + 1) factor | Document length | Repeated query term |
|---|---|---|---|
| Pyserini 2.5.0 | No [2] | Rounded to one byte [2, 3] | Not checked |
| bm25s 0.3.17, variant `lucene` | No [7] | Exact token count [8] | Counted once per occurrence [8] |
| rank_bm25 0.2.2, `BM25Okapi` | Yes [9] | Exact token count [9] | Counted once per occurrence [9] |
| tantivy 0.27.0 | Yes [10] | Rounded to one byte [11] | Not checked |

- **Pyserini version.** Pyserini scores through Lucene. The Pyserini 2.5.0
  README shows Lucene 10.5.0 [5], and Anserini 2.4.0 uses Lucene 10.5.0 [6].
  This research did not verify which Anserini version Pyserini 2.5.0 loads.
- **Lucene length.** Lucene stores the length of each document in one byte
  [3]. Lengths up to about 40 terms stay exact.
- **Lucene rounding.** Lucene rounds longer lengths down: 100 becomes 96, and
  1,000 becomes 984 (computed from the code [3]). The average length uses the
  exact total [2].
- **tantivy length.** tantivy uses a fixed table of 256 lengths. The table is
  exact up to 40 terms, then the steps grow: 40, 42, 44 … 56, 60, 64 … [11].
- **Scores of tantivy and Lucene.** tantivy multiplies by (k1 + 1) and Lucene
  does not. With the same k1 and b, the scores differ in size. Their rounding
  tables also differ, so the order can differ for long documents (inference).
- **bm25s storage.** bm25s computes the full weight of each term in each
  document when it builds the index. A query only adds stored values [7].

## Tokenizers of the four tools

| Tool | Lowercase | Stopwords | Stemming | Word splitting |
|---|---|---|---|---|
| Pyserini (Anserini default) | Yes [12] | Lucene English list, 33 words [12, 14] | Porter [12] | Lucene `StandardTokenizer`, then removal of a trailing "'s" [12] |
| bm25s `tokenize` | Yes [15] | English list, 33 words [15, 16] | None. The caller can pass a stemmer [15]. | The pattern `\b\w\w+\b`, which drops one-letter words [15] |
| rank_bm25 | No [17] | No [17] | No [17] | None. The caller passes a list of terms [17]. |
| tantivy-py, tokenizer `default` | Yes [18] | No [18] | No [18] | A split at every character that is not a letter or a digit. The filter removes words of 40 bytes or more [18]. |
| tantivy-py, tokenizer `en_stem` | Yes [18] | No [18] | Snowball English [18] | As `default` [18] |

- Pyserini indexes with the Anserini default analyzer, which uses Porter
  stemming and the Lucene stopword list [12, 13].
- tantivy-py uses the tokenizer `default` unless the schema names another one
  [18].
- rank_bm25 states that it "doesn't do any text preprocessing" [17].

## Ranking differences between tools

Two tools return a different top 100 when their scores put the documents in a
different order. A difference in the size of the scores alone changes
nothing. The facts above give four causes:

1. **The tokenizer.** It decides which words become the same term. The query
   word "running" matches the document word "run" only with stemming.
2. **k1 and b.** The defaults differ between the tools (see k1 and b). In the
   example, a change of b reverses the order of D1 and D2.
3. **The IDF variant.** It changes the order only when a term is in more than
   half of the documents. In the example, the survey's IDF puts the document
   without the term first.
4. **The length rounding.** Lucene and tantivy round long documents. Two
   documents with similar lengths can get the same stored length.

The (k1 + 1) factor is not a cause, because it does not change the order [1].

**Measured size of each cause:**

- **Variants.** Kamphuis et al. compared eight BM25 variants, including the
  Lucene rounding, on three newswire collections. They found "no significant
  effectiveness differences between them" [19].
- **Stemming and stopwords.** On the BEIR datasets, with bm25s, Snowball
  stemming raises the average nDCG@10 from 38.4 to 39.7 [20, Table 2].
  Stopword removal changes it by 0.1. The paper says that "the stopwords have
  minimal impact" on average [20].
- **k1 and b.** With bm25s and Snowball stemming on BEIR, k1 = 1.5 and
  b = 0.75 give an average nDCG@10 of 39.7. k1 = 0.9 and b = 0.4 give 41.1
  [20, Table 3]. The bm25s default has no stemmer, so its own default scores
  38.4 [20, Table 2].
- **Tuned values.** On MS MARCO passage, Anserini's tuned k1 and b raise
  MRR@10 from 0.1840 to 0.1892 [21].
- **Tools.** On BEIR at k1 = 1.5 and b = 0.75, Pyserini, rank_bm25 and bm25s
  score between 39.6 and 40.0. Elasticsearch scores 42.0 [20, Table 3].
- **Limits of the tool comparison.** The Pyserini value of 40.0 is an
  estimate, because one dataset ran out of memory [20, Table 3]. The paper
  does not verify the cause of the Elasticsearch gap.

So, on average, the tokenizer and the parameters change quality more than the
formula variant does (inference, from [19] and [20]).

## Open questions

- Which Anserini version Pyserini 2.5.0 loads. This research read Anserini
  2.4.0.
- How Pyserini and tantivy count a repeated query term.
- Which Snowball English algorithm tantivy's `en_stem` uses.
- This research did not read the original BM25 formula with k3 in the TREC-3
  paper. The note relies on the survey's account of it [1].
- The cause of the Elasticsearch gap on BEIR [20].

## Sources

1. https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf : S. Robertson, H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", Foundations and Trends in IR 3(4), 2009. Sections 3.1, 3.4.2, 3.4.4, 3.4.5, 3.5 and 3.5.1.
2. https://raw.githubusercontent.com/apache/lucene/releases/lucene/10.5.0/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java : IDF (line 103), avgdl (line 108), length table (line 116), score (lines 183, 231).
3. https://raw.githubusercontent.com/apache/lucene/releases/lucene/10.5.0/lucene/core/src/java/org/apache/lucene/util/SmallFloat.java : `intToByte4` and `byte4ToInt`.
4. https://raw.githubusercontent.com/castorini/pyserini/pyserini-2.5.0/pyserini/search/lucene/_searcher.py : `set_bm25(self, k1=float(0.9), b=float(0.4))` (line 584), `BM25Similarity` (line 677).
5. https://raw.githubusercontent.com/castorini/pyserini/pyserini-2.5.0/README.md : badge "Lucene-v10.5.0" (line 7).
6. https://raw.githubusercontent.com/castorini/anserini/anserini-2.4.0/pom.xml : `<lucene.version>10.5.0</lucene.version>` (line 29).
7. https://raw.githubusercontent.com/xhluca/bm25s/0.3.17/bm25s/scoring.py : term-frequency functions (lines 115–159), IDF functions (lines 178–219).
8. https://raw.githubusercontent.com/xhluca/bm25s/0.3.17/bm25s/__init__.py : defaults `k1=1.5`, `b=0.75`, `method="lucene"` (lines 146–149), query loop (line 316).
9. https://raw.githubusercontent.com/dorianbrown/rank_bm25/0.2.2/rank_bm25.py : `epsilon=0.25` (line 79), IDF (lines 96–106), score (lines 117–120).
10. https://raw.githubusercontent.com/quickwit-oss/tantivy/0.27.0/src/query/bm25.rs : `K1` and `B` (lines 8–9), IDF (lines 54–55), weight (line 159), term frequency (line 192).
11. https://raw.githubusercontent.com/quickwit-oss/tantivy/0.27.0/src/fieldnorm/code.rs : `FIELD_NORMS_TABLE`.
12. https://raw.githubusercontent.com/castorini/anserini/anserini-2.4.0/src/main/java/io/anserini/analysis/DefaultEnglishAnalyzer.java : filter chain (lines 57–71), `newDefaultInstance` with "porter" (lines 92–94).
13. https://raw.githubusercontent.com/castorini/anserini/anserini-2.4.0/src/main/java/io/anserini/index/IndexCollection.java : `DEFAULT_ANALYZER` (line 55).
14. https://raw.githubusercontent.com/apache/lucene/releases/lucene/10.5.0/lucene/analysis/common/src/java/org/apache/lucene/analysis/en/EnglishAnalyzer.java : the 33 stopwords (lines 46–50).
15. https://raw.githubusercontent.com/xhluca/bm25s/0.3.17/bm25s/tokenization.py : `tokenize` defaults (lines 569–579).
16. https://raw.githubusercontent.com/xhluca/bm25s/0.3.17/bm25s/stopwords.py : `STOPWORDS_EN`, 33 entries (counted).
17. https://raw.githubusercontent.com/dorianbrown/rank_bm25/0.2.2/README.md : "this package doesn't do any text preprocessing" (line 48).
18. https://raw.githubusercontent.com/quickwit-oss/tantivy/0.27.0/src/tokenizer/tokenizer_manager.rs : `default` and `en_stem` chains. Also tantivy-py 0.27.0 `src/schemabuilder.rs` (`TOKENIZER: &str = "default"`, line 32), `Cargo.toml` (`tantivy = "0.27.0"`, line 19), and tantivy `src/tokenizer/simple_tokenizer.rs` (`is_alphanumeric`, line 34) and `src/tokenizer/remove_long.rs` (`token.text.len() < self.token_length_limit`, line 36).
19. https://pmc.ncbi.nlm.nih.gov/articles/PMC7148026/ : C. Kamphuis, A. de Vries, L. Boytsov, J. Lin, "Which BM25 Do You Mean? A Large-Scale Reproducibility Study of Scoring Variants", ECIR 2020.
20. https://arxiv.org/html/2407.03618 : X. H. Lù, "BM25S: Orders of magnitude faster lexical search via eager sparse scoring", 2024. Tables 2 and 3.
21. https://raw.githubusercontent.com/castorini/anserini/master/docs/experiments-msmarco-passage.md : default and tuned k1 and b on MS MARCO passage dev (lines 370–372).
