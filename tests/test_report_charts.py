from bs4 import BeautifulSoup

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME
from secondpass.report.data import ReportData
from secondpass.report.evaluate import RunDetails, evaluate
from secondpass.report.latency import LatencyRow, latency_of
from secondpass.report.render import render_report
from secondpass.shared.runs import ScoredCandidate
from secondpass.variants.call_log import Attempt, Usage
from secondpass.variants.catalog import VariantName


def _report(cost: float | None = 0.003) -> ReportData:
    relevant = [ScoredCandidate("d1", 1.0)]
    evaluation = evaluate(
        {
            LOCAL_RUN_NAME: {"a": relevant, "b": [], "c": []},
            "first": {"a": [], "b": relevant, "c": relevant},
        },
        [(q, "d1", 3) for q in "abc"],
        "development",
        list("abc"),
        run_details={"first": RunDetails(VariantName.openrouter_cohere, 1)},
    )
    latency = latency_of(
        [
            Attempt(q, t, "ok", Usage(0.001), {}, None)
            for q, t in zip("abc", (99.0, 0.3, 0.7), strict=True)
        ]
    )
    return ReportData(evaluation, (LatencyRow("first", latency, None, cost),))


def test_quality_chart_labels_score_and_gain() -> None:
    html = BeautifulSoup(render_report(_report()), "html.parser")
    chart = html.select_one("#chart-quality svg")
    assert chart is not None
    assert "0.667" in chart.get_text()
    assert "+0.333" in chart.get_text()
    assert "BM25  0.333" in chart.get_text()


def test_setup_diagram_uses_the_color_of_the_reranker_in_the_charts() -> None:
    html = BeautifulSoup(render_report(_report()), "html.parser")
    box = html.select_one(".pipeline-diagram .pipeline-reranker")
    assert box is not None
    assert html.select(f'#chart-quality svg [fill="{box["fill"]}"]')


def test_efficiency_charts_show_actual_rates_and_skip_unknown_costs() -> None:
    html = BeautifulSoup(render_report(_report()), "html.parser")
    for name, value in (("cost", ": $1;"), ("latency", ": 0.5;")):
        point = html.select_one(f'#chart-{name} svg [aria-label*="Method: Cohere"]')
        assert point is not None
        assert value in str(point["aria-label"])
    unknown = BeautifulSoup(render_report(_report(None)), "html.parser")
    assert not unknown.select("#chart-cost svg")


def test_the_label_of_a_free_reranker_starts_right_of_the_axis() -> None:
    for cost, anchor in ((0.0, "start"), (0.003, "middle")):
        html = BeautifulSoup(render_report(_report(cost)), "html.parser")
        labels = [
            text
            for text in html.select("#chart-cost svg text")
            if text.get_text() == "Cohere"
        ]
        assert [label["text-anchor"] for label in labels] == [anchor]


def test_distribution_preserves_one_signed_difference_per_query() -> None:
    html = BeautifulSoup(render_report(_report()), "html.parser")
    marks = html.select('#chart-distribution svg [aria-label*="Query:"]')
    assert len(marks) == 3
    labels = [str(mark["aria-label"]) for mark in marks]
    assert any("Query: a" in label and "−1.000" in label for label in labels)
    assert any("Query: c" in label and "+1.000" in label for label in labels)


def test_each_chart_is_one_image_named_by_its_values() -> None:
    html = BeautifulSoup(render_report(_report()), "html.parser")
    charts = html.select(".chart")
    assert charts
    labels = {}
    for chart in charts:
        image = chart.parent
        assert image is not None
        assert image.get("role") == "img"
        labels[str(chart["id"])] = str(image["aria-label"])
    assert labels["chart-quality"].startswith("Mean nDCG@10 per reranker: Cohere")
    assert "at $1.00" in labels["chart-cost"]
