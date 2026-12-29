"""Reader-facing comparisons when a Variant lacks measurements."""

from bs4 import BeautifulSoup

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME
from secondpass.report.data import ReportData
from secondpass.report.evaluate import RunDetails, evaluate
from secondpass.report.render import render_report
from secondpass.shared.runs import ScoredCandidate
from secondpass.variants.catalog import VariantName


def test_query_outcomes_without_cost_or_latency() -> None:
    hit = [ScoredCandidate("d", 1.0)]
    evaluation = evaluate(
        {LOCAL_RUN_NAME: {"a": hit, "b": []}, "run": {"a": hit, "b": hit}},
        [("a", "d", 3), ("b", "d", 3)],
        "development",
        ["a", "b"],
        run_details={"run": RunDetails(VariantName.openrouter_cohere, 1)},
    )
    page = BeautifulSoup(render_report(ReportData(evaluation, ())), "html.parser")
    assert "cohere/rerank-5-pro" in page.get_text()
    assert "Holm correction requires all 6 tests" in page.get_text()
    assert "paired t-test" in page.get_text()
    consistency = page.select_one("#consistency")
    assert consistency is not None
    assert "Cohere improved 1 of 2 queries" in consistency.get_text()
    labels = [text.get_text() for text in consistency.select("svg text")]
    assert labels.count("Cohere") == 1
    assert labels.count("0 regressed") == 1
    assert not consistency.select("table")
    cost = page.select_one("#cost")
    assert cost is not None
    assert "No cost data available." in cost.get_text()
    assert "No warm timings available." in cost.get_text()


def test_report_explains_how_to_read_grade_and_rank_changes() -> None:
    relevant = ScoredCandidate("d", 1.0)
    other = ScoredCandidate("e", 0.0)
    runs = {
        LOCAL_RUN_NAME: {"a": [ScoredCandidate("e", 2.0), relevant]},
        "run": {"a": [relevant, other]},
    }
    evaluation = evaluate(
        runs,
        [("a", "d", 3)],
        "development",
        ["a"],
        run_details={"run": RunDetails(VariantName.local_bge, 1)},
    )
    page = BeautifulSoup(render_report(ReportData(evaluation, (), runs)), "html.parser")
    assert {move.get_text() for move in page.select("td .up")} == {"↑1"}
    assert not page.select("td .down")
    assert "missing" in page.get_text().lower()
    assert "↑ means" in page.get_text()


def test_one_query_and_run_that_fill_two_titles_appear_once() -> None:
    relevant = ScoredCandidate("d", 1.0)
    other = ScoredCandidate("e", 0.0)
    runs = {
        LOCAL_RUN_NAME: {"a": [ScoredCandidate("d", 2.0), other]},
        "run": {"a": [ScoredCandidate("e", 2.0), relevant]},
    }
    evaluation = evaluate(
        runs,
        [("a", "d", 3)],
        "development",
        ["a"],
        run_details={"run": RunDetails(VariantName.local_bge, 1)},
    )
    page = BeautifulSoup(render_report(ReportData(evaluation, (), runs)), "html.parser")
    titles = [
        span.get_text() for span in page.select("#examples summary > span:first-child")
    ]
    assert titles == ["Largest regression, also most remaining headroom"]
    assert {move.get_text() for move in page.select("td .down")} == {"↓1"}
    assert not page.select("td .up")
    captions = [title.get_text() for title in page.select(".example-table-title")]
    assert captions == ["Largest regression", "Most remaining headroom"]
    examples = page.select_one("#examples")
    assert examples is not None
    assert "No qualifying example." in examples.get_text()


def test_limits_answer_in_prose_and_appendix_starts_collapsed() -> None:
    hit = [ScoredCandidate("d", 1.0)]
    evaluation = evaluate(
        {LOCAL_RUN_NAME: {"a": hit}, "run": {"a": hit}},
        [("a", "d", 3)],
        "development",
        ["a"],
        run_details={"run": RunDetails(VariantName.openrouter_cohere, 1)},
    )
    page = BeautifulSoup(render_report(ReportData(evaluation, ())), "html.parser")
    limits = page.select_one("#limits")
    assert limits is not None
    assert not limits.select("table")
    assert "scores 1.000 nDCG@10" in limits.get_text()
    assert page.select_one("#coverage table") is not None
    parts = page.select("#appendix .appendix-part > details")
    assert parts
    assert not any(part.has_attr("open") for part in parts)


def test_sections_open_with_their_heading_and_fonts_are_embedded() -> None:
    hit = [ScoredCandidate("d", 1.0)]
    evaluation = evaluate(
        {LOCAL_RUN_NAME: {"a": hit}, "run": {"a": hit}},
        [("a", "d", 3)],
        "development",
        ["a"],
        run_details={"run": RunDetails(VariantName.openrouter_cohere, 1)},
    )
    html = render_report(ReportData(evaluation, ()))
    page = BeautifulSoup(html, "html.parser")
    texts = page.select(".spread > .section-text:first-child")
    assert len(texts) == len(page.select(".spread"))
    assert all(text.select_one(":scope > h2:first-child") for text in texts)
    for family in ("Source Serif 4", "Source Sans 3", "Barlow"):
        assert f"@font-face{{font-family:'{family}'" in html
    assert "font-style:italic" in html
