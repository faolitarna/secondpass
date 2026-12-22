import json
from pathlib import Path

import pytest

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.report.evaluate import (
    Evaluation,
    MissingQueryError,
    RunDetails,
    evaluate,
)
from secondpass.shared.files import InvalidDataError
from secondpass.shared.runs import ScoredCandidate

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
    assert evaluation.metrics == ["nDCG@10", "Judged@10"]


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
        {"bm25": RUN, "run-1": RUN},
        QRELS,
        "development",
        query_ids=["q2", "q1"],
        run_details={"run-1": RunDetails("bge", 1)},
    )
    path = tmp_path / "results" / "development" / "scores.json"

    evaluation.save(path)

    saved = json.loads(path.read_text())
    assert saved["query_ids"] == ["q2", "q1"]
    assert saved["runs"]["bm25"] == {
        "scores": {
            "nDCG@10": [1.0, pytest.approx(0.796708, abs=1e-6)],
            "Judged@10": [1.0, 1.0],
        }
    }
    assert saved["runs"]["run-1"]["variant"] == "bge"
    assert saved["runs"]["run-1"]["run_number"] == 1
    assert "scores" not in saved
    assert Evaluation.load(path) == evaluation


@pytest.mark.parametrize("with_details", [False, True])
def test_loads_an_earlier_score_export(tmp_path: Path, with_details: bool) -> None:
    path = tmp_path / "scores.json"
    data: dict[str, object] = {
        "subset": "development",
        "query_ids": ["q1"],
        "scores": [
            {"run": "run-1", "query_id": "q1", "metric": "nDCG@10", "value": 0.5}
        ],
    }
    if with_details:
        data["runs"] = {"run-1": {"variant": "bge", "run_number": 1}}
    path.write_text(json.dumps(data))

    evaluation = Evaluation.load(path)

    assert evaluation.per_query("run-1", "nDCG@10") == {"q1": 0.5}
    assert evaluation.run_details == (
        {"run-1": RunDetails("bge", 1)} if with_details else {}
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


def test_judged_counts_grade_zero_but_excludes_holes_and_rank_eleven() -> None:
    run = {"q": [ScoredCandidate(str(i), -float(i)) for i in range(1, 12)]}
    qrels = [("q", "1", 0), ("q", "2", 3), ("q", "11", 2)]
    evaluation = evaluate({"run": run}, qrels, "development", ["q"])

    assert evaluation.mean("run", "Judged@10") == 0.2


def test_only_first_stages_have_candidate_metrics_against_all_grades(
    tmp_path: Path,
) -> None:
    qrels = [("q", "a", 3), ("q", "b", 2), ("q", "c", 1)]
    runs = {
        LOCAL_RUN_NAME: [
            ScoredCandidate("hole", 4),
            ScoredCandidate("c", 3),
            ScoredCandidate("a", 2),
        ],
        PUBLISHED_RUN_NAME: [
            ScoredCandidate("b", 3),
            ScoredCandidate("a", 2),
            ScoredCandidate("c", 1),
        ],
    }
    runs["variant"] = runs[LOCAL_RUN_NAME]
    evaluation = evaluate(
        {name: {"q": docs} for name, docs in runs.items()},
        qrels,
        "development",
        ["q"],
        run_details={"variant": RunDetails("bge", 1)},
    )
    path = tmp_path / "scores.json"
    evaluation.save(path)
    saved = Evaluation.load(path)
    assert saved == evaluation
    assert saved.metrics == ["nDCG@10", "Judged@10"]
    assert saved.per_query(LOCAL_RUN_NAME, "Recall@100") == {"q": 0.5}
    assert saved.mean(PUBLISHED_RUN_NAME, "Recall@100") == 1
    # The best local order has Grades 3 and 1. The ideal has 3, 2 and 1.
    assert saved.mean(LOCAL_RUN_NAME, "Oracle nDCG@10") == pytest.approx(
        3.63092975 / 4.7618595
    )
    assert saved.mean(PUBLISHED_RUN_NAME, "Oracle nDCG@10") == 1
    for metric in ("Recall@100", "Oracle nDCG@10"):
        with pytest.raises(KeyError):
            saved.per_query("variant", metric)


def test_scoring_preserves_the_smallest_score_difference() -> None:
    run = {"q": [ScoredCandidate("a", 1.0), ScoredCandidate("z", 0.9999999999999999)]}
    result = evaluate({"model": run}, [("q", "z", 3)], "development", ["q"])
    assert result.mean("model", "nDCG@10") == pytest.approx(0.630930, abs=1e-6)
