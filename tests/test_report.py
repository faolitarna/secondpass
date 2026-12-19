from pathlib import Path

from bs4 import BeautifulSoup

from secondpass.call_log import Attempt, Usage, append_attempt
from secondpass.evaluate import Evaluation, RunDetails, evaluate
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.latency import Latency, LatencyRow, latency_of
from secondpass.report import (
    ReportData,
    read_report_data,
    render_report,
    run_label,
)
from secondpass.runs import ScoredCandidate
from secondpass.variant_runs import VariantRun
from secondpass.variants import VariantName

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
    from secondpass.variant_measurements import VariantMeasurements

    row = LatencyRow(
        "perfect",
        latency_of([]),
        VariantMeasurements("<i>chip</i>", None, None, None),
    )

    html = render_report(ReportData(_evaluation(), (row,)))

    assert "<i>chip</i>" not in html


def test_variant_report_counts_billed_failures_only_in_cost_and_retries(
    data_in: Path,
) -> None:
    cohere = VariantRun(
        VariantName.openrouter_cohere, data_in / "cohere" / "run-0001-a.run", 1
    )
    missing = VariantRun(VariantName.local_bge, data_in / "bge" / "run-0001-b.run", 1)
    log = cohere.call_log
    append_attempt(log, Attempt("q1", 9.0, "timeout", Usage(0.25), None, None))
    append_attempt(log, Attempt("q1", 2.0, "ok", Usage(0.5), {"d1": 1.0}, None))

    evaluation = evaluate(
        {"cohere": {"q1": []}, "bge": {"q1": []}}, QRELS, "development", ["q1"]
    )
    data = read_report_data(evaluation, {"cohere": cohere, "bge": missing})
    rows = data.latency_rows

    assert data.costs == {"cohere": 0.75, "bge": None}
    assert [row.run_name for row in rows] == ["cohere", "bge"]
    assert rows[0].latency.cold_start_seconds == 2.0
    assert rows[0].latency.retries == 1
    assert rows[0].measurements is None
    assert rows[1].latency.query_count == 0


def test_report_distinguishes_run_ranges_from_per_query_changes(tmp_path: Path) -> None:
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
    scores = tmp_path / "scores.json"
    evaluation.save(scores)
    loaded = Evaluation.load(scores)
    assert loaded.run_details == evaluation.run_details

    html = render_report(ReportData(loaded, ()))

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


def test_report_corrects_the_p_values_across_six_pairs() -> None:
    query_ids = ["q1", "q2", "q3", "q4"]
    perfect = {query: [ScoredCandidate("d1", 1.0)] for query in query_ids}
    nearly = perfect | {"q4": []}
    empty = {query: [] for query in query_ids}
    evaluation = evaluate(
        {
            LOCAL_RUN_NAME: perfect,
            VariantName.local_bge: nearly,
            VariantName.openrouter_cohere: empty,
            VariantName.openrouter_typesafe_jev: empty,
        },
        [(query, "d1", 3) for query in query_ids],
        "development",
        query_ids,
    )

    html = render_report(ReportData(evaluation, ()))

    # For differences [1, 1, 1, 0], t = 3 with 3 degrees of freedom.
    # Holm multiplies this p-value by 4, after the two zero p-values.
    assert ["BGE reranker", "Cohere", "+0.750", "3", "1", "0", "0.231"] in _rows(
        html, "comparisons"
    )


def test_each_run_is_labelled_with_its_method_and_its_run_number() -> None:
    run = {"q1": [ScoredCandidate("d1", 1.0)]}
    evaluation = evaluate(
        {LOCAL_RUN_NAME: run, "run-a": run, "other": run},
        QRELS,
        "development",
        ["q1"],
        run_details={"run-a": RunDetails(VariantName.openrouter_cohere, 2)},
    )

    labels = {name: str(run_label(evaluation, name)) for name in evaluation.run_names}

    assert labels == {
        LOCAL_RUN_NAME: "Local BM25",
        "run-a": "Cohere · run 2",
        "other": "other",
    }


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


def test_headroom_counts_losses_even_when_local_bm25_matches_the_oracle() -> None:
    best = [ScoredCandidate("d1", 2), ScoredCandidate("d2", 1)]
    worst = [ScoredCandidate("d2", 2), ScoredCandidate("d1", 1)]
    evaluation = evaluate(
        {
            LOCAL_RUN_NAME: {"a": best, "b": worst},
            PUBLISHED_RUN_NAME: {"a": best, "b": best},
            "one": {"a": worst, "b": best},
            "two": {"a": worst, "b": worst},
        },
        [("a", "d1", 3), ("b", "d1", 3)],
        "development",
        ["a", "b"],
        run_details={"one": RunDetails("model", 1), "two": RunDetails("model", 2)},
    )
    (result,) = ReportData(evaluation, ()).improvements
    assert round(result.change, 6) == -0.092268
    assert result.share is not None
    assert round(result.share, 6) == -0.5
