from pathlib import Path

import pytest

from secondpass.runs import ScoredCandidate, read_run, top_candidates, write_run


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
