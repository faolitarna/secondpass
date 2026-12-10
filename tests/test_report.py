from secondpass.report import render_report


def test_report_has_one_row_per_run_with_its_score() -> None:
    html = render_report(
        {"bm25-published": 0.4936, "bge": 0.7012}, subset="dev", query_count=10
    )

    assert "<td>bm25-published</td><td>0.494</td>" in html
    assert "<td>bge</td><td>0.701</td>" in html
    assert "10 queries" in html


def test_report_escapes_run_names() -> None:
    html = render_report({"<b>x</b>": 0.5}, subset="dev", query_count=1)

    assert "<b>x</b>" not in html
