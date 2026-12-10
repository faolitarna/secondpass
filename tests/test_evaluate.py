import pytest

from secondpass.evaluate import MissingQueryError, evaluate
from secondpass.runs import ScoredCandidate as C

QRELS = [
    ("q1", "d1", 3),
    ("q1", "d2", 1),
    ("q2", "d3", 2),
    ("q3", "d4", 3),
]


def test_ndcg_at_10_uses_the_grade_as_gain_and_only_the_subset_queries() -> None:
    run = {
        # Swapped: DCG = 1/log2(2) + 3/log2(3) = 2.892789,
        # ideal = 3/log2(2) + 1/log2(3) = 3.630930, nDCG = 0.796706.
        "q1": [C("d2", 2.0), C("d1", 1.0)],
        # Perfect: nDCG = 1.
        "q2": [C("d3", 1.0)],
        # Outside the subset: its nDCG of 0 must not count.
        "q3": [C("dx", 1.0)],
    }

    scores = evaluate({"bm25": run}, QRELS, query_ids=["q1", "q2"])

    assert scores["bm25"] == pytest.approx((0.796706 + 1.0) / 2, abs=1e-6)


def test_a_subset_query_missing_from_a_run_is_an_error() -> None:
    run = {"q1": [C("d1", 1.0)]}

    with pytest.raises(MissingQueryError, match="q2"):
        evaluate({"bge": run}, QRELS, query_ids=["q1", "q2"])
