"""Reader-facing comparisons when a Variant lacks measurements."""

from bs4 import BeautifulSoup

from secondpass.evaluate import RunDetails, evaluate
from secondpass.first_stage import LOCAL_RUN_NAME
from secondpass.report import ReportData, render_report
from secondpass.runs import ScoredCandidate
from secondpass.variants import VariantName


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
    assert [
        cell.get_text(strip=True) for cell in page.select("#consistency tbody tr > *")
    ] == ["Cohere", "1", "1", "0"]
    assert [cell.get_text(strip=True) for cell in page.select("#cost tbody td")] == [
        "1.000",
        "unknown",
        "—",
        "—",
    ]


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
    assert "↑1" in page.get_text()
    assert "missing" in page.get_text().lower()
    assert "↑ means" in page.get_text()
