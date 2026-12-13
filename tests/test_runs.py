from pathlib import Path

from secondpass.runs import ScoredCandidate, read_run, top_candidates, write_run


def test_top_candidates_keeps_the_best_k_of_the_subset_queries_in_score_order() -> None:
    scored_docs = [
        ("q1", "d1", 10.0),
        ("q1", "d2", 30.0),
        ("q1", "d3", 20.0),
        ("q2", "d4", 5.0),
        ("q9", "d5", 99.0),
    ]

    run = top_candidates(scored_docs, query_ids=["q1", "q2"], k=2)

    assert run == {
        "q1": [ScoredCandidate("d2", 30.0), ScoredCandidate("d3", 20.0)],
        "q2": [ScoredCandidate("d4", 5.0)],
    }


def test_top_candidates_orders_equal_scores_as_trec_eval_does() -> None:
    # trec_eval compares IDs as text and puts the higher one first: "9" before "10".
    scored_docs = [("q1", "10", 1.0), ("q1", "9", 1.0), ("q1", "100", 1.0)]

    run = top_candidates(scored_docs, query_ids=["q1"], k=2)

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
