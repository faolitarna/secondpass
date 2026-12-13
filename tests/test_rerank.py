from collections.abc import Sequence

from secondpass.rerank import rerank
from secondpass.runs import ScoredCandidate


def score_by_length(query: str, document_texts: Sequence[str]) -> list[float]:
    # A fake Reranker: the longer document is the better one.
    return [float(len(document_text)) for document_text in document_texts]


def test_rerank_reorders_every_candidate_by_the_new_score() -> None:
    first_stage = {
        "q1": [
            ScoredCandidate("short", 9.0),
            ScoredCandidate("long", 5.0),
            ScoredCandidate("mid", 1.0),
        ]
    }
    document_texts = {"short": "a", "mid": "abc", "long": "abcdef"}

    run = rerank(first_stage, {"q1": "query"}, document_texts, score_by_length)

    assert run == {
        "q1": [
            ScoredCandidate("long", 6.0),
            ScoredCandidate("mid", 3.0),
            ScoredCandidate("short", 1.0),
        ]
    }


def test_rerank_gives_the_scorer_the_query_text() -> None:
    seen: list[str] = []

    def record(query: str, document_texts: Sequence[str]) -> list[float]:
        seen.append(query)
        return [0.0] * len(document_texts)

    rerank(
        {"q1": [ScoredCandidate("d1", 1.0)]},
        {"q1": "what is bm25"},
        {"d1": "x"},
        record,
    )

    assert seen == ["what is bm25"]
