from rich.console import Console
from rich.table import Table

from secondpass.evaluate import Evaluation, RunDetails, evaluate
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME, Measurements
from secondpass.latency import LatencyRow, latency_cells, latency_of
from secondpass.report import ReportData, run_scores
from secondpass.runs import ScoredCandidate
from secondpass.tables import (
    difference_table,
    first_stage_table,
    latency_table,
    score_table,
)
from secondpass.variants import VariantName

QRELS = [("q1", "d1", 3), ("q1", "d2", 1)]
QUERY_IDS = ["q1"]


def _evaluation() -> Evaluation:
    """Our run is perfect on q1, and the Published run has the two swapped."""
    ours = {"q1": [ScoredCandidate("d1", 2.0), ScoredCandidate("d2", 1.0)]}
    published = {"q1": [ScoredCandidate("d2", 2.0), ScoredCandidate("d1", 1.0)]}
    runs = {LOCAL_RUN_NAME: ours, PUBLISHED_RUN_NAME: published}
    return evaluate(runs, QRELS, "development", QUERY_IDS)


def _render(table: Table, width: int = 120) -> str:
    console = Console(record=True, width=width)
    console.print(table)
    return console.export_text()


def test_first_stage_table_shows_the_score_and_the_cost_of_each_run() -> None:
    measurements = {
        LOCAL_RUN_NAME: Measurements(
            indexing_seconds=423.0, peak_memory_bytes=3_900_000_000
        ),
        PUBLISHED_RUN_NAME: None,
    }

    table = first_stage_table(_evaluation(), measurements)

    assert table.title == "First stage, development subset"
    assert [column.header for column in table.columns] == [
        "Run",
        "nDCG@10",
        "indexing time",
        "peak RAM",
    ]
    assert table.row_count == 2
    text = _render(table)
    assert "7 min 3 s" in text
    assert "3.90 GB" in text


def test_means_table_labels_each_variant_run_with_its_run_number() -> None:
    run = {"q1": [ScoredCandidate("d1", 1.0)]}
    evaluation = evaluate(
        {"run-a": run},
        QRELS,
        "development",
        QUERY_IDS,
        run_details={"run-a": RunDetails(VariantName.local_bge, 1)},
    )

    assert "BGE reranker · run 1" in _render(score_table(run_scores(evaluation)))


def test_means_table_has_a_column_for_each_metric() -> None:
    table = score_table(run_scores(_evaluation()))

    assert table.title == "Means, development subset, 1 queries"
    assert [column.header for column in table.columns] == [
        "Run",
        "nDCG@10",
        "Judged@10",
    ]
    assert table.row_count == 2
    assert "1.000" in _render(table)


def test_difference_table_shows_each_query_with_the_signed_difference() -> None:
    table = difference_table(_evaluation(), {"q1": "what is a swap"})

    assert table.title == "Our BM25 against the Published run, nDCG@10 per query"
    assert [column.header for column in table.columns] == [
        "Query ID",
        "Query",
        "ours",
        "published",
        "difference",
    ]
    assert table.row_count == 1
    text = _render(table)
    assert "what is a swap" in text
    assert "+0.203" in text


def test_latency_table_shows_the_latency_and_the_machine_of_each_variant_run(
    local_latency_row: LatencyRow,
) -> None:
    rows = [local_latency_row, LatencyRow("old-run", latency_of([]), None)]

    table = latency_table(ReportData(_evaluation(), tuple(rows)))

    assert all(len(latency_cells(row)) + 1 == len(table.columns) for row in rows)
    assert [column.justify for column in table.columns] == [
        "left",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "left",
        "left",
    ]

    assert table.title == "Latency, development subset"
    assert [column.header for column in table.columns] == [
        "Run",
        "n",
        "p50",
        "p95",
        "cold start",
        "retries",
        "load time",
        "hardware",
        "UTC window",
    ]
    assert table.row_count == 2
    text = _render(table, width=200)
    assert "1.23 s" in text
    assert "2.50 s" in text
    assert "7.00 s" in text
    assert "4.50 s" in text
    assert "Apple M2 Pro, macOS 26.1, mps" in text
    assert "2026-12-18 10:00:00 to 10:09:30" in text
    assert "Only the successful attempt of a Query counts" in " ".join(text.split())
