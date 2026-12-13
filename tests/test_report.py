from secondpass.evaluate import evaluate
from secondpass.report import render_report
from secondpass.runs import ScoredCandidate

QRELS = [("q1", "d1", 3), ("q1", "d2", 0)]


def test_report_has_one_row_per_run_with_the_mean_of_each_metric() -> None:
    evaluation = evaluate(
        {
            "perfect": {"q1": [ScoredCandidate("d1", 2.0), ScoredCandidate("d2", 1.0)]},
            "empty": {"q1": []},
        },
        QRELS,
        "development",
        query_ids=["q1"],
    )

    html = render_report(evaluation, {"perfect": 0.0123, "empty": None})

    assert "<th>nDCG@10</th><th>cost</th>" in html
    assert "<tr><td>perfect</td><td>1.000</td><td>$0.0123</td></tr>" in html
    assert "<tr><td>empty</td><td>0.000</td><td>unknown</td></tr>" in html
    assert "1 queries" in html


def test_report_escapes_run_names() -> None:
    evaluation = evaluate(
        {"<b>x</b>": {"q1": [ScoredCandidate("d1", 1.0)]}},
        QRELS,
        "development",
        query_ids=["q1"],
    )

    html = render_report(evaluation, {})

    assert "<b>x</b>" not in html
