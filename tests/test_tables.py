from pathlib import Path

from rich.console import Console
from rich.table import Table

from secondpass import paths
from secondpass.evaluate import Evaluation, evaluate
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME, Measurements
from secondpass.runs import ScoredCandidate
from secondpass.tables import difference_table, first_stage_table, means_table

QRELS = [("q1", "d1", 3), ("q1", "d2", 1)]
QUERY_IDS = ["q1"]


def _evaluation() -> Evaluation:
    """Our run is perfect on q1, and the Published run has the two swapped."""
    ours = {"q1": [ScoredCandidate("d1", 2.0), ScoredCandidate("d2", 1.0)]}
    published = {"q1": [ScoredCandidate("d2", 2.0), ScoredCandidate("d1", 1.0)]}
    runs = {LOCAL_RUN_NAME: ours, PUBLISHED_RUN_NAME: published}
    return evaluate(runs, QRELS, "development", QUERY_IDS)


def _render(table: Table) -> str:
    console = Console(record=True, width=120)
    console.print(table)
    return console.export_text()


def test_first_stage_table_shows_the_score_and_the_cost_of_each_run(
    data_in: Path,
) -> None:
    Measurements(indexing_seconds=423.0, peak_memory_bytes=3_900_000_000).save(
        paths.measurements_file("development", LOCAL_RUN_NAME)
    )

    table = first_stage_table(_evaluation())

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


def test_means_table_has_a_column_for_each_metric() -> None:
    table = means_table(_evaluation())

    assert table.title == "Means, development subset, 1 queries"
    assert [column.header for column in table.columns] == ["Run", "nDCG@10"]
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
