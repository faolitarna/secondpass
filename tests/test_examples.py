"""Exploratory examples in the report."""

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME
from secondpass.report.data import RankMove, ReportData
from secondpass.report.evaluate import RunDetails, evaluate
from secondpass.report.examples import TITLES
from secondpass.shared.runs import Run, ScoredCandidate


def _run(order: str) -> Run:
    return {"q": [ScoredCandidate(doc, -float(i)) for i, doc in enumerate(order)]}


def _report(baseline: str, *orders: str) -> ReportData:
    runs = {LOCAL_RUN_NAME: _run(baseline)}
    details = {}
    for number, order in reversed(list(enumerate(orders, 1))):
        name = f"run-{number}"
        runs[name] = _run(order)
        details[name] = RunDetails("model", number)
    grades = {("q", "a"): 3, ("q", "b"): 2, ("q", "c"): 0}
    evaluation = evaluate(
        runs,
        [(q, d, g) for (q, d), g in grades.items()],
        "development",
        ["q"],
        run_details=details,
    )
    return ReportData(evaluation, (), runs)


def test_examples_choose_actual_runs_and_break_ties_by_run_number() -> None:
    gain, loss, gap = _report("bacd", "abcd", "dcba", "abcd").examples
    assert gain and gain.run_name == "run-1" and gain.score == gain.oracle
    assert loss and loss.run_name == "run-2" and loss.improvement < 0
    assert gap and gap.run_name == "run-2"


def test_examples_show_the_documents_that_contributed_in_each_direction() -> None:
    gain, loss, gap = _report("bacd", "abcd", "dcba").examples
    assert gain and loss and gap
    assert [doc.doc_id for doc in gain.documents] == ["a"]
    assert [doc.doc_id for doc in loss.documents] == ["b", "a"]
    assert [doc.doc_id for doc in gap.documents] == ["a", "b"]
    first = gap.documents[0]
    assert (first.grade, first.baseline_rank, first.run_rank) == (3, 2, 4)


def test_saved_scores_alone_cannot_show_actual_rankings() -> None:
    report = _report("bacd", "abcd")
    assert ReportData(report.evaluation, ()).examples == (None, None, None)


def test_zero_headroom_keeps_the_loss_but_has_no_percentage() -> None:
    report = _report("abcd", "bacd")
    (result,) = report.variants
    assert result.change < 0
    assert result.share is None
    gain, loss, gap = report.examples
    assert gain is None and loss and gap


def test_one_query_and_run_form_one_group_with_its_largest_moves() -> None:
    report = _report("bacd", "abcd", "dcba")
    groups = report.example_groups
    assert [[title for title, _ in group] for group in groups] == [
        [TITLES[0]],
        [TITLES[1], TITLES[2]],
    ]
    assert report.largest_moves == (RankMove(True, 2, 1), RankMove(False, 1, 3))
