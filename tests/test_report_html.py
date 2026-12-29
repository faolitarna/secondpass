from dataclasses import replace
from pathlib import Path

from bs4 import BeautifulSoup

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.report.data import (
    Findings,
    Lead,
    ReportData,
    RunLabel,
    read_report_data,
)
from secondpass.report.evaluate import Evaluation, RunDetails, evaluate
from secondpass.report.latency import Latency, LatencyRow, latency_of
from secondpass.report.render import (
    KeyNumber,
    conclusion,
    experiment_month,
    key_numbers,
    render_report,
    significance_summary,
)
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
    # The embedded font data can contain any letters, so check only the body.
    body = BeautifulSoup(html, "html.parser").body
    assert body is not None
    assert "p95" not in body.get_text()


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


_COHERE = RunLabel(VariantName.openrouter_cohere)
_JEV = RunLabel(VariantName.openrouter_typesafe_jev)
_FINDINGS = Findings(
    variant_count=2,
    baseline=0.4,
    quality=Lead(0.7, (_COHERE,)),
    latency=Lead(0.348, (_JEV,)),
    api_cost=Lead(0.436, (_COHERE,)),
    significant_improvements=2,
    significant_reranker_differences=0,
    reranker_comparisons=3,
)


def test_key_numbers_give_one_value_and_its_method() -> None:
    assert key_numbers(_FINDINGS) == [
        KeyNumber("0.700", "Highest nDCG@10", "Cohere Rerank 5 Pro"),
        KeyNumber("0.35 s", "Lowest median latency", "TypeSafe Jev 1.14"),
        KeyNumber(
            "$0.44", "Cheapest paid API per 1,000 queries", "Cohere Rerank 5 Pro"
        ),
    ]


def test_key_numbers_name_every_method_that_shares_the_lead() -> None:
    shared = replace(_FINDINGS, quality=Lead(0.7, (_COHERE, _JEV)))
    assert key_numbers(shared)[0].methods == "Cohere Rerank 5 Pro, TypeSafe Jev 1.14"


def test_key_numbers_leave_out_unknown_values_and_superlatives_for_one() -> None:
    single = replace(_FINDINGS, variant_count=1, latency=None, api_cost=None)
    assert key_numbers(single) == [KeyNumber("0.700", "nDCG@10", "Cohere Rerank 5 Pro")]


def test_significance_summary_says_what_the_tests_found() -> None:
    assert significance_summary(_FINDINGS) == (
        "Every reranker scored significantly higher than BM25 (0.400). "
        "The differences between the rerankers are not significant."
    )
    mixed = replace(
        _FINDINGS, significant_improvements=1, significant_reranker_differences=1
    )
    assert significance_summary(mixed) == (
        "1 of 2 rerankers scored significantly higher than BM25 (0.400). "
        "1 of 3 comparisons between rerankers found a significant difference."
    )
    untested = replace(_FINDINGS, significant_reranker_differences=None)
    assert significance_summary(untested).endswith("BM25 (0.400).")


def test_no_findings_without_variants_or_tests() -> None:
    assert key_numbers(None) == []
    assert significance_summary(None) == ""
    assert significance_summary(replace(_FINDINGS, significant_improvements=None)) == ""


def test_matrix_colors_only_the_significant_differences() -> None:
    hit = [ScoredCandidate("d", 1.0)]
    queries = ["a", "b"]
    evaluation = evaluate(
        {
            LOCAL_RUN_NAME: dict.fromkeys(queries, []),
            **{name: dict.fromkeys(queries, hit) for name in VariantName},
        },
        [(q, "d", 3) for q in queries],
        "development",
        queries,
        run_details={name: RunDetails(name, 1) for name in VariantName},
    )
    page = BeautifulSoup(render_report(ReportData(evaluation, ())), "html.parser")
    baseline, *rerankers = page.select(".matrix tbody tr")
    assert len(baseline.select("td.worse")) == 3
    assert not baseline.select("td.better")
    for row in rerankers:
        (better,) = row.select("td.better")
        assert better.get_text(" ", strip=True) == "+1.000 p < 0.001"
        assert not row.select("td.worse")
    note = page.select_one("#reliability .note")
    assert note is not None
    assert "Holm-adjusted for all 6 tests" in note.get_text()


def test_a_report_with_only_jev_claims_no_tests_and_no_other_rerankers() -> None:
    hit = [ScoredCandidate("d", 1.0)]
    jev = VariantName.openrouter_typesafe_jev
    evaluation = evaluate(
        {LOCAL_RUN_NAME: {"a": [], "b": hit}, jev: {"a": hit, "b": hit}},
        [("a", "d", 3), ("b", "d", 3)],
        "development",
        ["a", "b"],
        run_details={jev: RunDetails(jev, 1)},
    )
    page = BeautifulSoup(render_report(ReportData(evaluation, ())), "html.parser")
    assert "Jev is a decision model" in page.get_text()
    assert "The other rerankers" not in page.get_text()
    note = page.select_one("#reliability .note")
    assert note is not None
    assert "The test results are not available" in note.get_text()
    assert "Holm-adjusted" not in note.get_text()
    assert not page.select(".matrix .better, .matrix .worse")


def _measured(name: VariantName, seconds: float, cost: float) -> LatencyRow:
    attempts = [
        Attempt(q, seconds, "ok", Usage(cost), {}, "2026-12-18T20:00:00+00:00")
        for q in ("a", "b")
    ]
    return LatencyRow(name, latency_of(attempts), None, cost)


def test_the_conclusion_appears_only_when_the_results_support_its_text() -> None:
    hit = [ScoredCandidate("d", 1.0)]
    queries = ["a", "b"]
    evaluation = evaluate(
        {
            LOCAL_RUN_NAME: dict.fromkeys(queries, [ScoredCandidate("x", 2.0), *hit]),
            **{name: dict.fromkeys(queries, hit) for name in VariantName},
        },
        [(q, "d", 3) for q in queries],
        "development",
        queries,
        run_details={name: RunDetails(name, 1) for name in VariantName},
    )
    bge = _measured(VariantName.local_bge, 2.0, 0.0)
    cohere = _measured(VariantName.openrouter_cohere, 0.5, 0.001)
    jev = _measured(VariantName.openrouter_typesafe_jev, 0.3, 0.002)
    data = ReportData(evaluation, (bge, cohere, jev))

    found = conclusion(data)
    assert found is not None
    assert (found.lowest_p50, found.highest_p50) == (0.3, 2.0)
    assert [option.cost_per_1000 for option in found.options] == [0, 0, 0.5, 1]
    assert experiment_month(data) == "December 2026"
    page = BeautifulSoup(render_report(data), "html.parser")
    section = page.select_one("#conclusion")
    assert section is not None
    assert "an extra 0.30 to 2.00 seconds" in " ".join(section.get_text().split())
    cost = page.select_one("#cost")
    assert cost is not None
    assert "Jev cost $1.00 per 1,000 queries" in cost.get_text()

    slow_jev = _measured(VariantName.openrouter_typesafe_jev, 0.9, 0.002)
    assert conclusion(ReportData(evaluation, (bge, cohere, slow_jev))) is None
    assert conclusion(ReportData(evaluation, ())) is None
    assert experiment_month(ReportData(evaluation, ())) == ""
