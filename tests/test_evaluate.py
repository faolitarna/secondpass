import json
from pathlib import Path

import pytest

from secondpass.evaluate import Evaluation, MissingQueryError, RunDetails, evaluate
from secondpass.files import InvalidDataError
from secondpass.runs import ScoredCandidate

QRELS = [
    ("q1", "d1", 3),
    ("q1", "d2", 1),
    ("q2", "d3", 2),
    ("q3", "d4", 3),
]
RUN = {
    # Swapped: DCG = 1/log2(2) + 3/log2(3) = 2.892789,
    # ideal = 3/log2(2) + 1/log2(3) = 3.630930, nDCG = 0.796708.
    "q1": [ScoredCandidate("d2", 2.0), ScoredCandidate("d1", 1.0)],
    # Perfect: nDCG = 1.
    "q2": [ScoredCandidate("d3", 1.0)],
    # Outside the subset: its nDCG of 0 must not count.
    "q3": [ScoredCandidate("dx", 1.0)],
}


def test_ndcg_at_10_per_query_uses_the_grade_as_gain_and_only_the_subset() -> None:
    evaluation = evaluate({"bm25": RUN}, QRELS, "development", query_ids=["q1", "q2"])

    per_query = evaluation.per_query("bm25", "nDCG@10")

    assert list(per_query) == ["q1", "q2"]
    assert per_query["q1"] == pytest.approx(0.796708, abs=1e-6)
    assert per_query["q2"] == pytest.approx(1.0)


def test_the_mean_is_the_mean_of_the_per_query_scores() -> None:
    evaluation = evaluate({"bm25": RUN}, QRELS, "development", query_ids=["q1", "q2"])

    assert evaluation.mean("bm25", "nDCG@10") == pytest.approx(
        (0.796708 + 1.0) / 2, abs=1e-6
    )


def test_runs_and_metrics_keep_their_order() -> None:
    evaluation = evaluate(
        {"bm25": RUN, "bge": RUN}, QRELS, "development", query_ids=["q1", "q2"]
    )

    assert evaluation.run_names == ["bm25", "bge"]
    assert evaluation.metrics == ["nDCG@10"]


def test_a_subset_query_missing_from_a_run_is_an_error() -> None:
    run = {"q1": [ScoredCandidate("d1", 1.0)]}

    with pytest.raises(MissingQueryError, match="q2"):
        evaluate({"bge": run}, QRELS, "development", query_ids=["q1", "q2"])


def test_a_subset_query_without_grades_is_an_error() -> None:
    run = {"q1": [ScoredCandidate("d1", 1.0)], "q9": [ScoredCandidate("d1", 1.0)]}

    with pytest.raises(MissingQueryError, match="q9"):
        evaluate({"bge": run}, QRELS, "development", query_ids=["q1", "q9"])


def test_a_saved_evaluation_groups_scores_in_query_order(tmp_path: Path) -> None:
    evaluation = evaluate(
        {"bm25": RUN, "pass-1": RUN},
        QRELS,
        "development",
        query_ids=["q2", "q1"],
        run_details={"pass-1": RunDetails("bge", 1)},
    )
    path = tmp_path / "results" / "development" / "scores.json"

    evaluation.save(path)

    saved = json.loads(path.read_text())
    assert saved["query_ids"] == ["q2", "q1"]
    assert saved["runs"]["bm25"] == {
        "scores": {"nDCG@10": [1.0, pytest.approx(0.796708, abs=1e-6)]}
    }
    assert saved["runs"]["pass-1"]["variant"] == "bge"
    assert saved["runs"]["pass-1"]["pass_number"] == 1
    assert "scores" not in saved
    assert Evaluation.load(path) == evaluation


@pytest.mark.parametrize("with_details", [False, True])
def test_loads_an_earlier_score_export(tmp_path: Path, with_details: bool) -> None:
    path = tmp_path / "scores.json"
    data: dict[str, object] = {
        "subset": "development",
        "query_ids": ["q1"],
        "scores": [
            {"run": "pass-1", "query_id": "q1", "metric": "nDCG@10", "value": 0.5}
        ],
    }
    if with_details:
        data["runs"] = {"pass-1": {"variant": "bge", "pass_number": 1}}
    path.write_text(json.dumps(data))

    evaluation = Evaluation.load(path)

    assert evaluation.per_query("pass-1", "nDCG@10") == {"q1": 0.5}
    assert evaluation.run_details == (
        {"pass-1": RunDetails("bge", 1)} if with_details else {}
    )


def test_rejects_a_score_array_with_missing_queries(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    path.write_text(
        json.dumps(
            {
                "subset": "development",
                "query_ids": ["q1", "q2"],
                "runs": {"bm25": {"scores": {"nDCG@10": [0.5]}}},
            }
        )
    )

    with pytest.raises(InvalidDataError, match="Run bm25 needs one"):
        Evaluation.load(path)
