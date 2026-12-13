# secondpass

The language of the reranking experiments: a first search pass selects
candidates, and rerankers reorder them.

## Language

**Query**:
A text search request.

**Document**:
One item that the search can return.
_Avoid_: passage, item

**First stage**:
The search that selects the **Candidates** for a **Query**. Here it is BM25.
_Avoid_: first pass, retriever

**Candidate**:
A **Document** that the **First stage** returns for a **Query**.

**Second stage**:
The step where a **Reranker** reorders the **Candidates**.
_Avoid_: second pass

**Reranker**:
A model that gives each **Candidate** a new score for the **Query**.

**Arm**:
One **Reranker** setting that an experiment compares.
_Avoid_: variant, system

## Evaluation

**Grade**:
The integer that says how relevant a **Document** is for a **Query**, for
example 0 to 3.
_Avoid_: label, judgment, relevance score

**Qrels**:
The file of **Grades**, with one line for each judged **Query**–**Document**
pair.

**Pool**:
The **Documents** that annotators judged for one **Query**.

**Hole**:
A **Document** without a **Grade** in the top k of a **Run**.
_Avoid_: unjudged document

**Run**:
The ranked list of **Documents** that the **First stage** or an **Arm**
returns for each **Query**.

**Metric**:
A way to score a **Run** against the **Qrels**, for example nDCG@10.
_Avoid_: measure

**Evaluation**:
The score of each **Run** on each **Query** for each **Metric**, from
checking the **Runs** against the **Qrels**. The mean of a **Metric** over
the **Queries** is computed from these scores.
_Avoid_: results, scores

**Published run**:
A ranked **Run** of a BM25 **First stage** that another group published for
the same **Queries**. It checks our own **First stage**.
_Avoid_: official run, scoreddocs, top1000, baseline

**Development subset**:
A small fixed set of **Queries** for building and checking the pipeline
quickly. It stays in the **All-judged subset**.
_Avoid_: dev set, sample

**All-judged subset**:
All 97 **Queries** of TREC DL 2019 and 2020 that have **Grades**. The full
evaluation uses it.
_Avoid_: all, full set
