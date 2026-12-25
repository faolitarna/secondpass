from dataclasses import replace
from pathlib import Path

from bs4 import BeautifulSoup

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.report.data import (
    Findings,
    LatencyLead,
    ReportData,
    RunLabel,
    read_report_data,
)
from secondpass.report.evaluate import Evaluation, RunDetails, evaluate
from secondpass.report.latency import Latency, LatencyRow, latency_of
from secondpass.report.render import finding_texts, render_report
from secondpass.shared.runs import ScoredCandidate
from secondpass.variants.call_log import Attempt, Usage, append_attempt
from secondpass.variants.catalog import VariantName
from secondpass.variants.runs import VariantRun

QRELS = [("q1", "d1", 3), ("q1", "d2", 0)]


def _rows(html: str, section: str) -> list[list[str]]:
    return [
        [cell.get_text(" ", strip=True) for cell in row.select("th, td")]
        for row in BeautifulSoup(html, "html.parser").select(
            f"#{section} tr:not(.comparison-group)"
        )
    ]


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

    costs = [
        LatencyRow("perfect", latency_of([]), None, 0.0123),
        LatencyRow("empty", latency_of([]), None, None),
    ]

    html = render_report(ReportData(evaluation, tuple(costs)))

    header, perfect, empty = _rows(html, "quality")
    assert header[:4] == ["Method", "Runs", "Mean nDCG@10", "Total cost (USD)"]
    assert perfect[:4] == ["perfect", "1", "1.000", "$0.0123"]
    assert empty[:4] == ["empty", "1", "0.000", "unknown"]
    assert "1 query" in html


def test_report_escapes_run_names() -> None:
    evaluation = evaluate(
        {"<b>x</b>": {"q1": [ScoredCandidate("d1", 1.0)]}},
        QRELS,
        "development",
        query_ids=["q1"],
    )

    html = render_report(ReportData(evaluation, ()))

    assert "<b>x</b>" not in html


def _evaluation() -> Evaluation:
    return evaluate(
        {"perfect": {"q1": [ScoredCandidate("d1", 2.0), ScoredCandidate("d2", 1.0)]}},
        QRELS,
        "development",
        query_ids=["q1"],
    )


def test_report_shows_the_latency_table_apart_from_the_quality_table() -> None:
    latency = Latency(
        query_count=9,
        p50=1.5,
        p95=2.25,
        cold_start_seconds=7.0,
        retries=2,
        first_started_at="2026-12-18T10:00:00+00:00",
        last_started_at="2026-12-18T10:05:00+00:00",
    )
    rows = [LatencyRow("perfect", latency, None, 0.0123)]

    html = render_report(ReportData(_evaluation(), tuple(rows)))

    assert _rows(html, "quality")
    assert BeautifulSoup(html, "html.parser").select_one("#latency details") is not None
    headers, values = _rows(html, "latency")
    assert headers == [
        "Run",
        "n",
        "p50",
        "p95",
        "cold start",
        "retries",
        "load time",
        "hardware",
        "UTC window",
        "Cost",
    ]
    assert values == [
        "perfect",
        "9",
        "1.50 s",
        "2.25 s",
        "7.00 s",
        "2",
        "-",
        "-",
        "2026-12-18 10:00:00 to 10:05:00",
        "$0.0123",
    ]
    assert "Only the successful attempt of a Query counts" in html


def test_report_has_no_latency_table_without_variant_runs() -> None:
    html = render_report(ReportData(_evaluation(), ()))

    assert not _rows(html, "latency")
    assert "p95" not in html


def test_report_escapes_the_hardware() -> None:
    from secondpass.variants.measurements import VariantMeasurements

    row = LatencyRow(
        "perfect",
        latency_of([]),
        VariantMeasurements("<i>chip</i>", None, None, None),
    )

    html = render_report(ReportData(_evaluation(), (row,)))

    assert "<i>chip</i>" not in html


def test_report_distinguishes_run_ranges_from_per_query_changes() -> None:
    relevant = [ScoredCandidate("d1", 1.0)]
    first = {"q1": relevant, "q2": []}
    second = {"q1": [], "q2": relevant}
    variant = VariantName.openrouter_cohere
    methods = {
        LOCAL_RUN_NAME: first,
        PUBLISHED_RUN_NAME: first,
        "run-a": first,
        "run-b": second,
        VariantName.local_bge: first,
        VariantName.openrouter_typesafe_jev: second,
    }
    evaluation = evaluate(
        methods,
        [("q1", "d1", 3), ("q2", "d1", 3)],
        "development",
        ["q1", "q2"],
        run_details={"run-a": RunDetails(variant, 1), "run-b": RunDetails(variant, 2)},
    )

    html = render_report(ReportData(evaluation, ()))

    assert ["Cohere", "2", "0.500", "-", "0.500–0.500", "1.000"] in _rows(
        html, "quality"
    )
    comparisons = _rows(html, "comparisons")[1:]
    assert ["Local BM25", "Cohere", "+0.000", "1", "0", "1", "1"] in comparisons
    assert len(comparisons) == 6
    groups = BeautifulSoup(html, "html.parser").select("#comparisons tbody")
    assert [
        heading.get_text()
        for group in groups
        for heading in group.select("th[scope=rowgroup]")
    ] == [
        "Local BM25 vs rerankers",
        "Reranker vs reranker",
    ]
    assert [len(group.select("tr:has(td)")) for group in groups] == [3, 3]
    assert all("Published BM25" not in row for row in comparisons)
    method_ids = BeautifulSoup(html, "html.parser").select(".method-ids code")
    assert variant in [method.get_text() for method in method_ids]


def test_report_data_is_read_once_from_the_files_of_each_variant_run(
    data_in: Path,
) -> None:
    run = VariantRun(VariantName.local_bge, data_in / "bge" / "run-0001-a.run", 1)
    append_attempt(
        run.call_log, Attempt("q1", 2.0, "ok", Usage(0.5), {"d1": 1.0}, None)
    )
    evaluation = evaluate(
        {"bge-run": {"q1": [ScoredCandidate("d1", 1.0)]}},
        QRELS,
        "development",
        ["q1"],
        run_details={"bge-run": RunDetails(VariantName.local_bge, 1)},
    )

    data = read_report_data(evaluation, {"bge-run": run})
    run.call_log.unlink()
    html = render_report(data)

    assert data.costs == {"bge-run": 0.5}
    assert ["BGE reranker", "1", "1.000", "$0.5000"] in [
        row[:4] for row in _rows(html, "quality")
    ]


_FINDINGS = Findings(
    variant_count=1,
    changes=(1 / 6,),
    significant_improvements=None,
    significant_reranker_differences=None,
    reranker_comparisons=0,
    headroom_shares=(0.25,),
    latency=None,
    wins=(1,),
    query_count=3,
)
_TWO_VARIANTS = replace(_FINDINGS, variant_count=2, changes=(0.1, 0.3), wins=(1, 2))


def test_findings_without_tests_or_latency_count_the_improved_queries() -> None:
    assert finding_texts(_FINDINGS) == [
        ("+0.167", "change in mean nDCG@10 relative to local BM25."),
        ("25.0%", "of the gap to the best possible order was closed."),
        ("1 of 3", "queries improved over local BM25."),
    ]


def test_findings_name_the_significant_rerankers_and_the_single_latency() -> None:
    lead = LatencyLead(2.5, (RunLabel(VariantName.openrouter_cohere),), 2.0, None)
    texts = finding_texts(replace(_FINDINGS, significant_improvements=1, latency=lead))
    assert texts[0][1].endswith(" Every reranker improved significantly.")
    assert texts[2] == (
        "2.500 s",
        "median latency. API charges per 1,000 queries were $2.00.",
    )


def test_findings_compare_the_fastest_reranker_with_a_cheaper_api() -> None:
    cohere, jev = (
        RunLabel(VariantName.openrouter_cohere),
        RunLabel(VariantName.openrouter_typesafe_jev),
    )
    lead = LatencyLead(1.0, (cohere,), 3.0, jev)
    texts = finding_texts(
        replace(_TWO_VARIANTS, significant_improvements=1, latency=lead)
    )
    assert texts[0] == (
        "+0.100 to +0.300",
        "change in mean nDCG@10 relative to local BM25. "
        "1 of 2 rerankers improved significantly.",
    )
    assert texts[2] == (
        "1.000 s",
        "Cohere had the fastest median latency. Jev had lower API charges than Cohere.",
    )
    shared = LatencyLead(1.0, (cohere, jev), None, None)
    assert finding_texts(replace(_TWO_VARIANTS, latency=shared))[2] == (
        "1.000 s",
        "2 rerankers shared the fastest median.",
    )


def test_findings_say_whether_the_rerankers_differ_significantly() -> None:
    tested = replace(_TWO_VARIANTS, significant_improvements=2, reranker_comparisons=3)
    same = finding_texts(replace(tested, significant_reranker_differences=0))
    assert same[0][1].endswith(
        " The differences between the rerankers are not significant."
    )
    different = finding_texts(replace(tested, significant_reranker_differences=1))
    assert different[0][1].endswith(
        " 1 of 3 comparisons between rerankers found a significant difference."
    )


def test_no_findings_without_variants() -> None:
    assert finding_texts(None) == []


def test_findings_without_headroom_or_a_known_cost() -> None:
    lead = LatencyLead(2.5, (RunLabel(VariantName.local_bge),), None, None)
    texts = finding_texts(replace(_FINDINGS, headroom_shares=(), latency=lead))
    assert texts[1] == ("No headroom", "Local BM25 already matches the oracle.")
    assert texts[2] == ("2.500 s", "median latency.")
