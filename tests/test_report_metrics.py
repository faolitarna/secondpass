from pathlib import Path

import pytest

from secondpass.call_log import Attempt, Usage, append_attempt
from secondpass.evaluate import Evaluation, RunDetails, evaluate
from secondpass.first_stage import LOCAL_RUN_NAME
from secondpass.report import read_report_data
from secondpass.runs import ScoredCandidate
from secondpass.variant_runs import VariantRun
from secondpass.variants import VariantName

MODEL = VariantName.openrouter_cohere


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
    assert (
        "2.500 s",
        "median latency. API charges per 1,000 queries were $2.00.",
    ) in data.findings


def test_findings_omit_missing_measurements_and_unavailable_tests() -> None:
    data = read_report_data(_evaluation(), {})
    (row,) = data.variants
    assert (row.cost_per_1000, row.p50, row.p95) == (None, None, None)
    assert data.findings == [
        ("+0.167", "change in mean nDCG@10 relative to local BM25."),
        ("25.0%", "of the gap to the best possible order was closed."),
        ("1 of 3", "queries improved over local BM25."),
    ]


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
    assert "Every reranker improved significantly." in data.findings[0][1]
    assert len(data.findings) == 3


def test_one_missing_run_cost_prevents_reporting_partial_spend(data_in: Path) -> None:
    run = VariantRun(MODEL, data_in / "first" / "run-0001-a.run", 1)
    append_attempt(run.call_log, Attempt("a", 9, "ok", Usage(0.1), {"d": 1.0}, None))
    data = read_report_data(_evaluation(), {"first": run})
    (row,) = data.variants
    assert row.cost_per_1000 is None
    assert data.quality_rows[-1].cost == "unknown"
