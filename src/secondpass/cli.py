"""The secondpass command line: one command for each step of the pipeline."""

from collections.abc import Callable, Iterator
from enum import StrEnum
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import Progress

from secondpass.checked_runs import (
    CANDIDATE_COUNT,
    check_first_stage,
    first_stages,
    read_checked_runs,
)
from secondpass.first_stage.retrieve import (
    FIRST_STAGE_RUN_NAMES,
    FirstStageError,
    read_measurements,
    write_first_stage_runs,
)
from secondpass.report.tables import difference_table, first_stage_table
from secondpass.shared import paths
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError, command_hint
from secondpass.shared.subset import subset_queries
from secondpass.variants.adapter import CallFailedError, VariantAdapter
from secondpass.variants.call_log import format_cost
from secondpass.variants.catalog import VARIANTS, Variant, VariantName
from secondpass.variants.rerank import RerankJob, make_variant_run
from secondpass.variants.runs import (
    VariantRun,
    has_first_stage_files,
    lock_variant,
    plan_runs,
    rerank_hint,
)

app = typer.Typer(
    help="Measure when reranking pays off: a BM25 first stage and rerankers.",
    no_args_is_help=True,
)
console = Console()
errors = Console(stderr=True)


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


@app.command()
def retrieve(
    subset: SubsetOption = Subset.development,
) -> None:
    """Run the first stage: BM25 selects the candidates for each query.

    Our own BM25 searches a PyTerrier index of all documents, built on the first
    run. The Published run of castorini is read next to it, as the check of our
    setup.
    """
    from secondpass.first_stage.published_run import PublishedRunError
    from secondpass.report.evaluate import evaluate as evaluate_runs
    from secondpass.shared import trec_dl
    from secondpass.shared.config import (
        JavaSettings,
        MissingJavaError,
        require_java_home,
    )

    try:
        require_java_home(JavaSettings())
    except MissingJavaError as err:
        _stop(str(err))
    queries = subset_queries(subset)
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
                first_stages(read_documents),
                subset,
                queries,
                CANDIDATE_COUNT,
                fetch_document_texts,
            )
        except (
            FirstStageError,
            InvalidDataError,
            PublishedRunError,
            StaleFileError,
        ) as err:
            _stop(str(err))
    for name in kept_run_names:
        console.print(
            f"[yellow]Kept the existing {name} run. To redo it, delete "
            f"{paths.run_file(subset, name)}.[/yellow]"
        )
    try:
        evaluation = evaluate_runs(runs, trec_dl.qrels(), subset, list(queries))
        measurements = {
            name: read_measurements(subset, name) for name in evaluation.run_names
        }
    except InvalidDataError as err:
        _stop(str(err))
    console.print(first_stage_table(evaluation, measurements))
    console.print(f"The runs are in {paths.runs_dir(subset)}.")


def _load_variant(variant: Variant) -> VariantAdapter:
    console.print(f"Loading {variant.name}.")
    return variant.load()


def _make_variant_run_with_progress(
    job: RerankJob, run: VariantRun, run_count: int | None
) -> float | None:
    """Make the Run of the Variant with a progress bar, and return its cost."""
    from secondpass.shared.config import MissingApiKeyError

    variant = job.variant
    with Progress(console=console) as progress:
        task = progress.add_task(
            f"Reranking with {variant.name}", total=len(job.queries)
        )
        try:
            return make_variant_run(
                job,
                run,
                lambda: _load_variant(variant),
                after_query=lambda: progress.advance(task),
            )
        except (StaleFileError, MissingApiKeyError, InvalidDataError) as err:
            _stop(str(err))
        except CallFailedError as err:
            _stop(
                f"{err} The Call log {run.call_log} "
                f"keeps the finished queries. "
                f"Run {rerank_hint(job.subset, variant, run_count)} again to resume."
            )


@app.command()
def rerank(
    subset: SubsetOption = Subset.development,
    variant_name: VariantOption = VariantName.local_bge,
    run_count: Annotated[
        int | None,
        typer.Option("--runs", min=1, help="Number of Runs in the current set."),
    ] = None,
) -> None:
    """Reorder the candidates of the first stage with one Variant.

    Make the Runs in order. Skip completed Runs and resume stopped ones from
    their Call logs. Write each Run file when every Query is done.
    """
    variant = VARIANTS[variant_name]
    if not has_first_stage_files(subset, variant):
        _stop(f"Run {command_hint('retrieve', subset)} first.")
    queries = subset_queries(subset)
    try:
        check_first_stage(subset, variant.first_stage, queries, first_stages())
        with lock_variant(subset, variant_name):
            _make_runs(RerankJob(subset, variant, queries), run_count)
    except (StaleFileError, InvalidDataError) as err:
        _stop(str(err))


def _make_runs(job: RerankJob, run_count: int | None) -> None:
    for planned in plan_runs(job.subset, job.variant, run_count):
        if planned.completed:
            console.print(
                f"[yellow]Skipped: {planned.run.path} exists. "
                "Delete it to redo.[/yellow]"
            )
            continue
        cost = _make_variant_run_with_progress(job, planned.run, run_count)
        console.print(
            f"Wrote {planned.run.path}. Cost of the run: {format_cost(cost)}."
        )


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
    """Score each run against the qrels and write the HTML reports."""
    from secondpass.report.charts import quality_chart_png
    from secondpass.report.data import read_report_data
    from secondpass.report.evaluate import RunDetails
    from secondpass.report.evaluate import evaluate as evaluate_runs
    from secondpass.report.render import render_report
    from secondpass.shared import trec_dl

    queries = subset_queries(subset)
    try:
        checked = read_checked_runs(subset, queries, first_stages())
    except (StaleFileError, InvalidDataError) as err:
        _stop(str(err))
    if not checked.runs:
        _stop(
            f"No run files in {paths.runs_dir(subset)}. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    if bm25_verification and not all(
        name in checked.runs for name in FIRST_STAGE_RUN_NAMES
    ):
        _stop(
            "The BM25 verification needs both First stage Runs. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    try:
        evaluation = evaluate_runs(
            checked.runs,
            trec_dl.qrels(),
            subset,
            list(queries),
            run_details={
                name: RunDetails(run.variant, run.run_number)
                for name, run in checked.variant_runs.items()
            },
        )
        data = read_report_data(evaluation, checked.variant_runs, rankings=checked.runs)
    except InvalidDataError as err:
        _stop(str(err))

    # Create all output before the first write, so that a failure leaves no new
    # scores next to an old report.
    report_html = render_report(data)
    interactive_html = render_report(data, interactive=True)
    charts = {dark: quality_chart_png(data, dark=dark) for dark in (False, True)}

    out = paths.scores_file(subset)
    evaluation.save(out)
    if bm25_verification:
        console.print(difference_table(evaluation, queries))
    report = paths.report_file(subset)
    report.write_text(report_html)
    interactive = paths.interactive_report_file(subset)
    interactive.parent.mkdir(parents=True, exist_ok=True)
    interactive.write_text(interactive_html)
    for dark, chart in charts.items():
        if chart is not None:
            paths.quality_chart_file(subset, dark=dark).write_bytes(chart)
    console.print(f"Wrote {out}.")
    console.print(f"Report: {report.as_uri()}")
    console.print(f"Interactive: {interactive.as_uri()}")
