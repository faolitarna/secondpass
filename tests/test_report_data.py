from pathlib import Path

import pytest

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.report.data import (
    Lead,
    ReportData,
    RunLabel,
    read_report_data,
    run_label,
)
from secondpass.report.evaluate import Evaluation, RunDetails, evaluate
from secondpass.shared.runs import ScoredCandidate
from secondpass.variants.call_log import Attempt, Usage, append_attempt
from secondpass.variants.catalog import VariantName
from secondpass.variants.runs import VariantRun

MODEL = VariantName.openrouter_cohere
QRELS = [("q1", "d1", 3), ("q1", "d2", 0)]


def _evaluation() -> Evaluation:
    hit = [ScoredCandidate("d", 1.0)]
    miss = [ScoredCandidate(str(i), 20 - i) for i in range(10)] + hit
    return evaluate(
        {
            LOCAL_RUN_NAME: {"a": hit, "b": miss, "c": miss},
            "first": {"a": miss, "b": hit, "c": miss},
            "second": {"a": hit, "b": hit, "c": miss},
        },
        [(q, "d", 3) for q in "abc"],
        "development",
        list("abc"),
        run_details={"first": RunDetails(MODEL, 1), "second": RunDetails(MODEL, 2)},
    )


def test_pool_successes_after_each_cold_start_and_bill_all_attempts(
    data_in: Path,
) -> None:
    runs = {}
    for number, (name, times) in enumerate(
        [("first", [100, 1, 2]), ("second", [200, 3, 10])], 1
    ):
        run = VariantRun(MODEL, data_in / name / f"run-{number:04}-a.run", number)
        runs[name] = run
        append_attempt(
            run.call_log, Attempt("a", 9, "timeout", Usage(0.003), None, None)
        )
        for q, seconds in zip("abc", times, strict=True):
            append_attempt(
                run.call_log, Attempt(q, seconds, "ok", Usage(0.001), {"d": 1.0}, None)
            )
    data = read_report_data(_evaluation(), runs)
    for run in runs.values():
        run.call_log.unlink()
    (row,) = data.variants
    # The four warm times are 1, 2, 3, 10. The six executions cost $0.012.
    assert row.p50 == 2.5
    assert row.p95 == pytest.approx(8.95)
    assert row.cost_per_1000 == pytest.approx(2)
    assert row.per_query == (0.5, 1, 0)
    assert row.changes == (-0.5, 1, 0)
    assert row.run_means == (1 / 3, 2 / 3)
    assert (row.wins, row.ties, row.losses) == (1, 1, 1)
    assert data.findings is not None
    assert data.findings.latency == Lead(2.5, (RunLabel(MODEL),))
    cost = data.findings.api_cost
    assert cost is not None
    assert cost.value == pytest.approx(2)


def test_findings_omit_missing_measurements_and_unavailable_tests() -> None:
    data = read_report_data(_evaluation(), {})
    (row,) = data.variants
    assert (row.cost_per_1000, row.p50, row.p95) == (None, None, None)
    findings = data.findings
    assert findings is not None
    assert findings.quality.value == pytest.approx(0.5)
    assert findings.baseline == pytest.approx(1 / 3)
    assert findings.significant_improvements is None
    assert (findings.latency, findings.api_cost) == (None, None)
    assert findings.variant_count == 1


def test_findings_count_only_significant_improvements_over_baseline() -> None:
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
    data = read_report_data(evaluation, {})
    assert data.findings is not None
    assert data.findings.significant_improvements == len(VariantName)
    # All Variants have the same score, so they share the lead.
    assert len(data.findings.quality.leaders) == len(VariantName)


def test_the_matrix_shows_each_pair_in_both_directions() -> None:
    matrix = read_report_data(_evaluation(), {}).comparison_matrix
    assert [label.method for label, _ in matrix] == [LOCAL_RUN_NAME, MODEL]
    (itself, down), (up, _) = (cells for _, cells in matrix)
    assert itself is None
    assert down is not None and up is not None
    assert up.difference == pytest.approx(1 / 6)
    assert down.difference == pytest.approx(-1 / 6)
    assert not up.is_significant


def test_one_missing_run_cost_prevents_reporting_partial_spend(data_in: Path) -> None:
    run = VariantRun(MODEL, data_in / "first" / "run-0001-a.run", 1)
    append_attempt(run.call_log, Attempt("a", 9, "ok", Usage(0.1), {"d": 1.0}, None))
    data = read_report_data(_evaluation(), {"first": run})
    (row,) = data.variants
    assert row.cost_per_1000 is None
    assert data.quality_rows[-1].total_cost is None
    assert data.quality_rows[-1].has_cost_data


def test_report_data_counts_billed_failures_only_in_cost_and_retries(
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


def test_comparisons_correct_the_p_values_across_six_pairs() -> None:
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

    comparisons = ReportData(evaluation, ()).comparisons

    # For differences [1, 1, 1, 0], t = 3 with 3 degrees of freedom.
    # Holm multiplies this p-value by 4, after the two zero p-values.
    (pair,) = [
        pair
        for pair in comparisons
        if (pair.first, pair.second)
        == (VariantName.local_bge, VariantName.openrouter_cohere)
    ]
    assert len(comparisons) == 6
    assert (pair.mean_difference, pair.wins, pair.ties, pair.losses) == (0.75, 3, 1, 0)
    assert pair.adjusted_p_value == pytest.approx(0.2306, abs=1e-4)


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
    (result,) = ReportData(evaluation, ()).variants
    assert round(result.change, 6) == -0.092268
    assert result.share is not None
    assert round(result.share, 6) == -0.5


def test_local_bm25_means_are_missing_without_its_run() -> None:
    data = ReportData(_evaluation(), ())
    assert data.local_bm25_mean("nDCG@10") == pytest.approx(1 / 3)
    other = evaluate(
        {"other": {"a": [ScoredCandidate("d", 1.0)]}},
        [("a", "d", 3)],
        "development",
        ["a"],
    )
    assert ReportData(other, ()).local_bm25_mean("nDCG@10") is None


def test_significance_counts_split_bm25_and_reranker_comparisons() -> None:
    query_ids = [f"q{number}" for number in range(8)]
    hit = {query: [ScoredCandidate("d1", 1.0)] for query in query_ids}
    miss = {query: [] for query in query_ids}
    evaluation = evaluate(
        {
            LOCAL_RUN_NAME: miss,
            VariantName.local_bge: hit,
            VariantName.openrouter_cohere: hit,
            VariantName.openrouter_typesafe_jev: miss,
        },
        [(query, "d1", 3) for query in query_ids],
        "development",
        query_ids,
    )
    data = ReportData(evaluation, ())
    assert len(data.bm25_comparisons) == 3
    assert len(data.reranker_comparisons) == 3
    assert data.has_adjusted_p_values
    # Identical scores give no p-value, so only the hit-against-miss pairs count.
    assert data.significant_improvements == 2
    assert data.significant_reranker_differences == 2


def test_format_cost_marks_an_unknown_cost() -> None:
    from secondpass.variants.call_log import format_cost

    assert (format_cost(0.0123), format_cost(None)) == ("$0.0123", "unknown")
