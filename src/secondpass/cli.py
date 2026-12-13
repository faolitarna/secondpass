"""The secondpass command line: one command for each step of the pipeline."""

from collections.abc import Callable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from secondpass import paths
from secondpass.document_texts import read_document_texts
from secondpass.evaluate import NDCG, Evaluation
from secondpass.first_stage import (
    LOCAL_RUN_NAME,
    PUBLISHED_RUN_NAME,
    FirstStageError,
    read_measurements,
    write_first_stage_runs,
)
from secondpass.record import (
    StaleFileError,
    check_record,
    command_hint,
    save_record,
)
from secondpass.rerank import VariantAdapter
from secondpass.runs import Run, read_run, write_run
from secondpass.subset import read_subset
from secondpass.variants import VARIANTS, Variant, VariantName, is_variant

app = typer.Typer(
    help="Measure when reranking pays off: a BM25 first stage and rerankers.",
    no_args_is_help=True,
)
console = Console()
errors = Console(stderr=True)

# Settled in AGENTS.md: each Reranker reorders the top 100 Candidates.
CANDIDATE_COUNT = 100
# The First stage Runs come first in every table, ours before the Published run.
FIRST_STAGE_RUN_NAMES = (LOCAL_RUN_NAME, PUBLISHED_RUN_NAME)


class Subset(StrEnum):
    """The Queries a command works on."""

    development = "development"
    all_judged = "all-judged"


SUBSET_HELP = (
    "The queries to work on, from subsets/<name>.txt. development: a small set "
    "to check the pipeline. all-judged: the full evaluation."
)
SubsetOption = Annotated[Subset, typer.Option(help=SUBSET_HELP)]
VariantOption = Annotated[
    VariantName,
    typer.Option(
        "--variant", help="The Variant to run: the route and the full model ID."
    ),
]


def _stop(message: str) -> NoReturn:
    errors.print(f"[red]{message}[/red]")
    raise typer.Exit(code=1)


def _queries(subset: Subset) -> dict[str, str]:
    """The ID and text of each Query of the subset."""
    from secondpass import trec_dl

    texts = trec_dl.queries()
    return {
        query_id: texts[query_id] for query_id in read_subset(paths.subset_file(subset))
    }


def _variant_inputs(subset: Subset, variant: Variant) -> tuple[Path, Path]:
    """The First stage Run of a Variant and the text of its Candidates."""
    return (
        paths.run_file(subset, variant.first_stage),
        paths.document_texts_file(subset, variant.first_stage),
    )


def _variant_record(subset: Subset, variant: Variant) -> dict[str, object]:
    return variant.record(*_variant_inputs(subset, variant))


def _rerank_hint(subset: Subset, variant: Variant) -> str:
    return f"`secondpass rerank --subset {subset} --variant {variant.name}`"


def _expected_record(
    subset: Subset, name: str, queries: dict[str, str]
) -> tuple[dict[str, object], str]:
    """The record a current Run has, and the command that makes the Run."""
    from secondpass import local_bm25, published_run

    path = paths.run_file(subset, name)
    retrieve_command = command_hint("retrieve", subset)
    if name == LOCAL_RUN_NAME:
        record = local_bm25.run_record(queries, CANDIDATE_COUNT)
        return record, retrieve_command
    if name == PUBLISHED_RUN_NAME:
        record = published_run.run_record(queries, CANDIDATE_COUNT)
        return record, retrieve_command
    if is_variant(name):
        variant = VARIANTS[VariantName(name)]
        if not all(
            input_path.exists() for input_path in _variant_inputs(subset, variant)
        ):
            # The Run of the Variant may still be current, so do not ask to delete it.
            raise StaleFileError(
                f"{path} needs its first stage. Run {retrieve_command} first."
            )
        return _variant_record(subset, variant), _rerank_hint(subset, variant)
    raise StaleFileError(
        f"{path} is not a Run that this program knows. Move it out of the folder."
    )


def _check_run(subset: Subset, name: str, queries: dict[str, str]) -> None:
    """Stop if the Run file `name` is stale, or if no command writes it."""
    path = paths.run_file(subset, name)
    record, command = _expected_record(subset, name, queries)
    check_record(path, record, path_to_delete=path, command=command)


def _first_stage_table(evaluation: Evaluation) -> Table:
    """nDCG@10 and the cost of the index, for each First stage Run."""
    table = Table(title=f"First stage, {evaluation.subset} subset")
    table.add_column("Run")
    for column in (NDCG, "indexing time", "peak RAM"):
        table.add_column(column, justify="right")
    for run_name in evaluation.run_names:
        measurements = read_measurements(evaluation.subset, run_name)
        duration, memory = "-", "-"
        if measurements is not None:
            minutes, seconds = divmod(round(measurements.indexing_seconds), 60)
            duration = f"{minutes} min {seconds} s"
            memory = f"{measurements.peak_memory_bytes / 1e9:.2f} GB"
        mean_ndcg = f"{evaluation.mean(run_name, NDCG):.3f}"
        table.add_row(run_name, mean_ndcg, duration, memory)
    return table


@app.command()
def retrieve(
    subset: SubsetOption = Subset.development,
) -> None:
    """Run the first stage: BM25 selects the candidates for each query.

    Our own BM25 searches a PyTerrier index of all documents, built on the first
    run. The Published run of castorini is read next to it, as the check of our
    setup.
    """
    from secondpass import trec_dl
    from secondpass.config import JavaSettings, MissingJavaError, require_java_home
    from secondpass.evaluate import evaluate as evaluate_runs
    from secondpass.local_bm25 import LocalBm25
    from secondpass.published_run import PublishedBm25, PublishedRunError

    try:
        require_java_home(JavaSettings())
    except MissingJavaError as err:
        _stop(str(err))
    queries = _queries(subset)
    with Progress(console=console) as progress:

        def add_progress_bar(label: str) -> Callable[[int], None]:
            task = progress.add_task(label, total=trec_dl.COLLECTION_SIZE)
            return lambda read_count: progress.advance(task, read_count)

        def read_documents() -> Iterator[tuple[str, str]]:
            return trec_dl.documents(add_progress_bar("Indexing documents"))

        def fetch_document_texts(doc_ids: set[str]) -> dict[str, str]:
            return trec_dl.document_texts(
                doc_ids, add_progress_bar("Reading documents")
            )

        try:
            runs, kept_run_names = write_first_stage_runs(
                [LocalBm25(paths.index_dir(), read_documents), PublishedBm25()],
                subset,
                queries,
                CANDIDATE_COUNT,
                fetch_document_texts,
            )
        except (FirstStageError, PublishedRunError, StaleFileError) as err:
            _stop(str(err))
    for name in kept_run_names:
        console.print(
            f"[yellow]Kept the existing {name} run. To redo it, delete "
            f"{paths.run_file(subset, name)}.[/yellow]"
        )
    evaluation = evaluate_runs(runs, trec_dl.qrels(), subset, list(queries))
    console.print(_first_stage_table(evaluation))
    console.print(f"The runs are in {paths.runs_dir(subset)}.")


def _check_call_log(
    subset: Subset, variant: Variant, record: dict[str, object]
) -> None:
    """Stop if the Call log of a stopped `rerank` command was made with other settings.

    A new Call log gets its record before the first Call.
    """
    call_log = paths.call_log_file(subset, variant.name)
    if call_log.exists():
        command = _rerank_hint(subset, variant)
        check_record(call_log, record, path_to_delete=call_log, command=command)
    else:
        save_record(call_log, record)


def _cost_text(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


def _rerank_record(
    subset: Subset, variant: Variant, queries: dict[str, str]
) -> dict[str, object] | None:
    """Check the files of a Variant Run and return its record.

    Return `None` when a current Run exists, so there is nothing to do.
    """
    run_path = paths.run_file(subset, variant.name)
    try:
        _check_run(subset, variant.first_stage, queries)
        if run_path.exists():
            _check_run(subset, variant.name, queries)
            return None
        record = _variant_record(subset, variant)
        _check_call_log(subset, variant, record)
    except StaleFileError as err:
        _stop(str(err))
    return record


def _load_variant(variant: Variant) -> VariantAdapter:
    console.print(f"Loading {variant.name}.")
    return variant.load()


def _rerank_with_progress(
    subset: Subset, variant: Variant, queries: dict[str, str]
) -> Run:
    """Run the Variant over the First stage, with a progress bar."""
    from secondpass.config import MissingApiKeyError
    from secondpass.rerank import CallFailedError
    from secondpass.rerank import rerank as rerank_candidates

    first_stage_path, document_texts_path = _variant_inputs(subset, variant)
    first_stage = read_run(first_stage_path)
    document_texts = read_document_texts(document_texts_path)
    call_log = paths.call_log_file(subset, variant.name)
    with Progress(console=console) as progress:
        task = progress.add_task(
            f"Reranking with {variant.name}", total=len(first_stage)
        )
        try:
            return rerank_candidates(
                first_stage,
                queries,
                document_texts,
                lambda: _load_variant(variant),
                call_log,
                after_query=lambda: progress.advance(task),
            )
        except MissingApiKeyError as err:
            _stop(str(err))
        except CallFailedError as err:
            _stop(
                f"{err} The Call log {call_log} keeps the finished queries. "
                f"Run {_rerank_hint(subset, variant)} again to resume."
            )


@app.command()
def rerank(
    subset: SubsetOption = Subset.development,
    variant_name: VariantOption = VariantName.local_bge,
) -> None:
    """Reorder the candidates of the first stage with one reranker Variant.

    Each Call is written to the Call log, so a stopped command resumes where it
    stopped. The run file is written when every query is done.
    """
    from secondpass.call_log import read_call_log, run_cost

    variant = VARIANTS[variant_name]
    run_path = paths.run_file(subset, variant.name)
    if not all(path.exists() for path in _variant_inputs(subset, variant)):
        _stop(f"Run {command_hint('retrieve', subset)} first.")
    queries = _queries(subset)
    record = _rerank_record(subset, variant, queries)
    if record is None:
        console.print(
            f"[yellow]Skipped: {run_path} exists. Delete it to redo.[/yellow]"
        )
        return
    run = _rerank_with_progress(subset, variant, queries)
    save_record(run_path, record)
    write_run(run_path, run, tag=variant.name)
    cost = run_cost(read_call_log(paths.call_log_file(subset, variant.name)))
    console.print(f"Wrote {run_path}. Cost of the run: {_cost_text(cost)}.")


def _difference_table(evaluation: Evaluation, texts: dict[str, str]) -> Table:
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
    for difference, query_id in sorted(
        (difference, query_id) for query_id, difference in differences.items()
    ):
        table.add_row(
            query_id,
            texts[query_id],
            f"{ours[query_id]:.3f}",
            f"{published[query_id]:.3f}",
            f"{difference:+.3f}",
        )
    return table


def _run_files_in_table_order(subset: Subset) -> list[Path]:
    """The run files of a subset: the First stage Runs, then the Variants by name."""
    first_stage_files = [paths.run_file(subset, name) for name in FIRST_STAGE_RUN_NAMES]
    other_files = sorted(
        set(paths.runs_dir(subset).glob("*.run")) - set(first_stage_files)
    )
    return [path for path in first_stage_files if path.exists()] + other_files


def _means_table(evaluation: Evaluation) -> Table:
    """The mean of each Metric for each Run."""
    title = f"Means, {evaluation.subset} subset, {len(evaluation.query_ids)} queries"
    table = Table(title=title)
    table.add_column("Run")
    for metric in evaluation.metrics:
        table.add_column(metric, justify="right")
    for run_name in evaluation.run_names:
        means = [evaluation.mean(run_name, metric) for metric in evaluation.metrics]
        table.add_row(run_name, *(f"{value:.3f}" for value in means))
    return table


def _read_checked_runs(
    subset: Subset, run_paths: list[Path], queries: dict[str, str]
) -> dict[str, Run]:
    """Read each Run, after a check that each one is current."""
    try:
        for path in run_paths:
            _check_run(subset, path.stem, queries)
    except StaleFileError as err:
        _stop(str(err))
    return {path.stem: read_run(path) for path in run_paths}


@app.command()
def evaluate(
    subset: SubsetOption = Subset.development,
    bm25_verification: Annotated[
        bool,
        typer.Option(
            "--bm25-verification",
            help="Also show nDCG@10 per query for our BM25 against the Published run.",
        ),
    ] = False,
) -> None:
    """Score each run against the qrels and write the HTML report."""
    from secondpass import trec_dl
    from secondpass.evaluate import evaluate as evaluate_runs
    from secondpass.report import render_report

    run_paths = _run_files_in_table_order(subset)
    if not run_paths:
        _stop(
            f"No run files in {paths.runs_dir(subset)}. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    if bm25_verification and not all(
        paths.run_file(subset, name).exists() for name in FIRST_STAGE_RUN_NAMES
    ):
        _stop(
            "The BM25 verification needs both First stage Runs. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    queries = _queries(subset)
    runs = _read_checked_runs(subset, run_paths, queries)
    evaluation = evaluate_runs(runs, trec_dl.qrels(), subset, list(queries))

    out = paths.scores_file(subset)
    evaluation.save(out)
    console.print(_means_table(evaluation))
    if bm25_verification:
        console.print(_difference_table(evaluation, queries))
    report = paths.report_file(subset)
    report.write_text(render_report(evaluation, _variant_costs(subset, evaluation)))
    console.print(f"Wrote {out}.")
    console.print(f"Report: {report.as_uri()}")


def _variant_costs(subset: Subset, evaluation: Evaluation) -> dict[str, float | None]:
    """The cost of each Variant Run, from its Call log. `None` if it is unknown."""
    from secondpass.call_log import read_call_log, run_cost

    costs: dict[str, float | None] = {}
    for run_name in evaluation.run_names:
        if is_variant(run_name):
            call_log = paths.call_log_file(subset, run_name)
            costs[run_name] = run_cost(read_call_log(call_log))
    return costs
