import math
from itertools import pairwise
from pathlib import Path

import pytest

from secondpass.shared.runs import (
    RunFileError,
    ScoredCandidate,
    rank_keeping_order,
    read_run,
    top_candidates,
    write_run,
)


def test_top_candidates_keeps_the_best_k_of_the_subset_queries_in_score_order() -> None:
    scored_documents = [
        ("q1", "d1", 10.0),
        ("q1", "d2", 30.0),
        ("q1", "d3", 20.0),
        ("q2", "d4", 5.0),
        ("q9", "d5", 99.0),
    ]

    run = top_candidates(scored_documents, query_ids=["q1", "q2"], candidate_count=2)

    assert run == {
        "q1": [ScoredCandidate("d2", 30.0), ScoredCandidate("d3", 20.0)],
        "q2": [ScoredCandidate("d4", 5.0)],
    }


def test_top_candidates_orders_equal_scores_as_trec_eval_does() -> None:
    # trec_eval compares IDs as text and puts the higher one first: "9" before "10".
    scored_documents = [("q1", "10", 1.0), ("q1", "9", 1.0), ("q1", "100", 1.0)]

    run = top_candidates(scored_documents, query_ids=["q1"], candidate_count=2)

    assert run == {"q1": [ScoredCandidate("9", 1.0), ScoredCandidate("100", 1.0)]}


def test_run_file_keeps_the_order_and_the_scores(tmp_path: Path) -> None:
    run = {
        "q1": [ScoredCandidate("d2", 30.5), ScoredCandidate("d3", 20.25)],
        "q2": [ScoredCandidate("d4", -1.0)],
    }
    path = tmp_path / "runs" / "local-bm25-pyterrier.run"

    write_run(path, run, tag="local-bm25-pyterrier")

    assert path.read_text().splitlines()[0] == "q1 Q0 d2 1 30.5 local-bm25-pyterrier"
    assert read_run(path) == run


def test_an_interrupted_write_keeps_the_old_run_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bge.run"
    write_run(path, {"q1": [ScoredCandidate("d1", 1.0)]}, tag="bge")
    old_content = path.read_text()
    write_text = Path.write_text

    def stop_halfway(file: Path, content: str) -> None:
        write_text(file, content[: len(content) // 2])
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", stop_halfway)

    with pytest.raises(KeyboardInterrupt):
        write_run(path, {"q2": [ScoredCandidate("d2", 2.0)]}, tag="bge")
    assert path.read_text() == old_content


def _ir_measures_order(candidates: list[ScoredCandidate]) -> list[str]:
    """The order in which ir_measures reads a Run: score, then document ID."""
    ordered = sorted(candidates, key=lambda c: (c.score, c.doc_id), reverse=True)
    return [candidate.doc_id for candidate in ordered]


TIED = [
    ScoredCandidate("b", 0.5),
    ScoredCandidate("z", 0.9),
    ScoredCandidate("a", 0.5),
    ScoredCandidate("m", 0.5),
]


def test_rank_keeping_order_keeps_the_input_order_of_tied_scores() -> None:
    ranked = rank_keeping_order(TIED)

    assert [candidate.doc_id for candidate in ranked] == ["z", "b", "a", "m"]


def test_rank_keeping_order_makes_the_scores_strictly_decreasing() -> None:
    scores = [candidate.score for candidate in rank_keeping_order(TIED)]

    assert all(higher > lower for higher, lower in pairwise(scores))
    assert scores[0] == 0.9
    assert scores[1] == 0.5
    assert scores[2] == math.nextafter(0.5, -math.inf)
    assert scores[3] == math.nextafter(scores[2], -math.inf)


def test_rank_keeping_order_does_not_change_untied_scores() -> None:
    candidates = [ScoredCandidate("a", 0.2), ScoredCandidate("b", 0.7)]

    assert rank_keeping_order(candidates) == [
        ScoredCandidate("b", 0.7),
        ScoredCandidate("a", 0.2),
    ]


def test_ir_measures_sorting_gives_the_order_of_rank_keeping_order() -> None:
    ranked = rank_keeping_order(TIED)

    assert _ir_measures_order(ranked) == [candidate.doc_id for candidate in ranked]


def test_a_run_file_that_is_not_text_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "bm25.run"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(RunFileError, match=r"bm25\.run"):
        read_run(path)
