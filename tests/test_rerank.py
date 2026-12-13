from collections.abc import Sequence

from secondpass.rerank import rerank
from secondpass.runs import ScoredCandidate


def score_by_length(query: str, passages: Sequence[str]) -> list[float]:
    # A fake Reranker: the longer passage is the better one.
    return [float(len(passage)) for passage in passages]


def test_rerank_reorders_every_candidate_by_the_new_score() -> None:
    first_stage = {
        "q1": [
            ScoredCandidate("short", 9.0),
            ScoredCandidate("long", 5.0),
            ScoredCandidate("mid", 1.0),
        ]
    }
    passages = {"short": "a", "mid": "abc", "long": "abcdef"}

    run = rerank(first_stage, {"q1": "query"}, passages, score_by_length)

    assert run == {
        "q1": [
            ScoredCandidate("long", 6.0),
            ScoredCandidate("mid", 3.0),
            ScoredCandidate("short", 1.0),
        ]
    }


def test_rerank_gives_the_scorer_the_query_text() -> None:
    seen: list[str] = []

    def record(query: str, passages: Sequence[str]) -> list[float]:
        seen.append(query)
        return [0.0] * len(passages)

    rerank(
        {"q1": [ScoredCandidate("d1", 1.0)]},
        {"q1": "what is bm25"},
        {"d1": "x"},
        record,
    )

    assert seen == ["what is bm25"]
