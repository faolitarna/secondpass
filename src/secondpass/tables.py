"""The Rich tables that the commands print: the scores and costs of the Runs."""

from collections.abc import Mapping

from rich.console import Console
from rich.table import Table
from rich.text import Text

from secondpass.evaluate import NDCG, Evaluation
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME, Measurements
from secondpass.latency import (
    LATENCY_LAYOUT,
    LATENCY_NOTE,
    latency_cells,
)
from secondpass.report import (
    ReportData,
    ScoreTable,
    example_tables,
    quality_tables,
    run_label,
)


def first_stage_table(
    evaluation: Evaluation, measurements: Mapping[str, Measurements | None]
) -> Table:
    """nDCG@10 and the cost of the index, for each First stage Run.

    `measurements` maps each Run name to its measurements, or to `None` when the
    Run has none.
    """
    table = Table(title=f"First stage, {evaluation.subset} subset")
    table.add_column("Run")
    for column in (NDCG, "indexing time", "peak RAM"):
        table.add_column(column, justify="right")
    for run_name in evaluation.run_names:
        measured = measurements[run_name]
        duration, memory = "-", "-"
        if measured is not None:
            minutes, seconds = divmod(round(measured.indexing_seconds), 60)
            duration = f"{minutes} min {seconds} s"
            memory = f"{measured.peak_memory_bytes / 1e9:.2f} GB"
        mean_ndcg = f"{evaluation.mean(run_name, NDCG):.3f}"
        table.add_row(run_name, mean_ndcg, duration, memory)
    return table


def score_table(scores: ScoreTable) -> Table:
    table = Table(title=scores.title)
    table.add_column(scores.columns[0])
    for column in scores.columns[1:]:
        table.add_column(column, justify="right")
    for row in scores.rows:
        table.add_row(*row)
    return table


def print_quality(
    console: Console,
    data: ReportData,
    queries: Mapping[str, str],
    texts: Mapping[str, str],
) -> None:
    for scores in quality_tables(data):
        console.print(score_table(scores))
    for title, example, summary in example_tables(data):
        console.print(title, style="bold")
        console.print(Text(summary))
        if example:
            console.print(Text(queries[example.query_id]))
            for doc in example.documents:
                grade = doc.grade if doc.grade is not None else "missing"
                console.print(
                    Text(
                        f"Document {doc.doc_id} · Grade {grade}"
                        f" · BM25 rank {doc.baseline_rank} → Run rank {doc.run_rank}",
                        style="bold",
                    )
                )
                console.print(Text(texts[doc.doc_id]))


def difference_table(evaluation: Evaluation, texts: dict[str, str]) -> Table:
    """nDCG@10 of each Query for our BM25 against the Published run."""
    ours = evaluation.per_query(LOCAL_RUN_NAME, NDCG)
    published = evaluation.per_query(PUBLISHED_RUN_NAME, NDCG)
    differences = {query_id: ours[query_id] - published[query_id] for query_id in ours}
    table = Table(title=f"Our BM25 against the Published run, {NDCG} per query")
    table.add_column("Query ID")
    table.add_column("Query")
    for column in ("ours", "published", "difference"):
        table.add_column(column, justify="right")
    # Worst for us first, so both ends of the table hold the large differences.
    # The Query ID decides a tie, so the order is the same every time.
    for query_id in sorted(
        differences, key=lambda query_id: (differences[query_id], query_id)
    ):
        table.add_row(
            query_id,
            texts[query_id],
            f"{ours[query_id]:.3f}",
            f"{published[query_id]:.3f}",
            f"{differences[query_id]:+.3f}",
        )
    return table


def latency_table(data: ReportData) -> Table:
    """The latency, load time, hardware and UTC window of each Variant Run."""
    evaluation = data.evaluation
    title = f"Latency, {evaluation.subset} subset"
    table = Table(title=title, caption=LATENCY_NOTE)
    for header, alignment in LATENCY_LAYOUT:
        table.add_column(header, justify=alignment)
    for row in data.latency_rows:
        label = str(run_label(evaluation, row.run_name))
        table.add_row(label, *latency_cells(row))
    return table
