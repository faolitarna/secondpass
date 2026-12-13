"""The Second stage: a Reranker gives each Candidate a new score."""

from collections.abc import Callable, Mapping, Sequence

from secondpass.runs import Run, ScoredCandidate, rank

# Scores the documents for one query, in the order given.
type Scorer = Callable[[str, Sequence[str]], Sequence[float]]


def rerank(
    first_stage: Run,
    queries: Mapping[str, str],
    document_texts: Mapping[str, str],
    score: Scorer,
    after_query: Callable[[], None] = lambda: None,
) -> Run:
    """Score the Candidates of each Query and sort them by the new score."""
    run: Run = {}
    for query_id, candidates in first_stage.items():
        texts = [document_texts[candidate.doc_id] for candidate in candidates]
        scores = score(queries[query_id], texts)
        run[query_id] = rank(
            ScoredCandidate(candidate.doc_id, float(new_score))
            for candidate, new_score in zip(candidates, scores, strict=True)
        )
        after_query()
    return run
