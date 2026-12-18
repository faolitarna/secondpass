from pathlib import Path

from secondpass import paths
from secondpass.call_log import Attempt, Usage, append_attempt
from secondpass.evaluate import Evaluation, evaluate
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.latency import Latency, LatencyRow, latency_of
from secondpass.report import render_report, variant_report_data
from secondpass.runs import ScoredCandidate
from secondpass.variant_runs import VariantRun
from secondpass.variants import VariantName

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

    html = render_report(evaluation, {"perfect": 0.0123, "empty": None}, [])

    assert "<th>nDCG@10</th><th>Cost</th>" in html
    assert "<tr><td>perfect</td><td>1</td><td>1.000</td><td>$0.0123</td>" in html
    assert "<tr><td>empty</td><td>1</td><td>0.000</td><td>unknown</td>" in html
    assert "1 queries" in html


def test_report_escapes_run_names() -> None:
    evaluation = evaluate(
        {"<b>x</b>": {"q1": [ScoredCandidate("d1", 1.0)]}},
        QRELS,
        "development",
        query_ids=["q1"],
    )

    html = render_report(evaluation, {}, [])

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

    html = render_report(_evaluation(), {}, rows)

    assert html.count("<table>") == 2
    assert (
        "<th>Run</th><th>n</th><th>p50</th><th>p95</th><th>cold start</th>"
        "<th>retries</th><th>load time</th><th>hardware</th><th>UTC window</th>"
    ) in html
    assert (
        "<tr><td>perfect</td><td>9</td><td>1.50 s</td><td>2.25 s</td><td>7.00 s</td>"
        "<td>2</td><td>-</td><td>-</td>"
        "<td>2026-12-18 10:00:00 to 10:05:00</td><td>$0.0123</td></tr>"
    ) in html
    assert "Only the successful attempt of a Query counts" in html


def test_report_has_no_latency_table_without_variant_runs() -> None:
    html = render_report(_evaluation(), {}, [])

    assert html.count("<table>") == 1
    assert "p95" not in html


def test_report_escapes_the_hardware() -> None:
    from secondpass.variant_measurements import VariantMeasurements

    row = LatencyRow(
        "perfect",
        latency_of([]),
        VariantMeasurements("<i>chip</i>", None, None, None),
    )

    html = render_report(_evaluation(), {}, [row])

    assert "<i>chip</i>" not in html


def test_variant_report_counts_billed_failures_only_in_cost_and_retries(
    data_in: Path,
) -> None:
    name = VariantName.openrouter_cohere
    missing = VariantName.local_bge
    run = {"q1": [ScoredCandidate("d1", 1.0)]}
    evaluation = evaluate(
        {name: run, missing: run}, QRELS, "development", query_ids=["q1"]
    )
    log = paths.call_log_file("development", name)
    append_attempt(log, Attempt("q1", 9.0, "timeout", Usage(0.25), None, None))
    append_attempt(log, Attempt("q1", 2.0, "ok", Usage(0.5), {"d1": 1.0}, None))

    costs, rows = variant_report_data(evaluation)

    assert costs == {name: 0.75, missing: None}
    assert [row.run_name for row in rows] == [name, missing]
    assert rows[0].latency.cold_start_seconds == 2.0
    assert rows[0].latency.retries == 1
    assert rows[0].measurements is None
    assert rows[1].latency.query_count == 0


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
        methods, [("q1", "d1", 3), ("q2", "d1", 3)], "development", ["q1", "q2"]
    )
    runs = {
        name: VariantRun(variant, Path(f"{name}.run")) for name in ("run-a", "run-b")
    }

    html = render_report(evaluation, {}, [], runs)

    assert (
        f"<td>{variant}</td><td>2</td><td>0.500</td><td>-</td>"
        "<td>0.500</td><td>0.500</td><td>1.000</td>"
    ) in html
    assert (
        f"<td>{LOCAL_RUN_NAME}</td><td>{variant}</td><td>+0.000</td>"
        "<td>1</td><td>0</td><td>1</td><td>1</td>"
    ) in html
    comparisons = html.split("<h2>Head-to-head comparisons</h2>")[1]
    assert comparisons.count("<tr><td>") == 6
    assert PUBLISHED_RUN_NAME not in comparisons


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

    html = render_report(evaluation, {}, [])

    # For differences [1, 1, 1, 0], t = 3 with 3 degrees of freedom.
    # Holm multiplies this p-value by 4, after the two zero p-values.
    assert (
        f"<td>{VariantName.local_bge}</td><td>{VariantName.openrouter_cohere}</td>"
        "<td>+0.750</td><td>3</td><td>1</td><td>0</td><td>0.231</td>"
    ) in html
