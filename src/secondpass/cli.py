"""The secondpass command line: one command for each step of the pipeline."""

from collections.abc import Callable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import Progress

from secondpass import paths
from secondpass.files import InvalidDataError
from secondpass.first_stage import (
    FIRST_STAGE_RUN_NAMES,
    LOCAL_RUN_NAME,
    FirstStage,
    FirstStageError,
    check_first_stage_run,
    read_measurements,
    write_first_stage_runs,
)
from secondpass.record import StaleFileError, command_hint
from secondpass.report import format_cost
from secondpass.rerank import VariantAdapter, make_variant_run
from secondpass.runs import Run, read_run
from secondpass.subset import subset_queries
from secondpass.tables import (
    difference_table,
    first_stage_table,
    latency_table,
    print_quality,
)
from secondpass.variant_runs import (
    VariantRun,
    completed_runs,
    has_first_stage_files,
    lock_variant,
    plan_runs,
    rerank_hint,
)
from secondpass.variants import VARIANTS, Variant, VariantName

app = typer.Typer(
    help="Measure when reranking pays off: a BM25 first stage and rerankers.",
    no_args_is_help=True,
)
console = Console()
errors = Console(stderr=True)

# See docs/reranker-comparison-design-and-predictions.md,
# section "Pipeline": each Reranker reorders the top 100 Candidates.
CANDIDATE_COUNT = 100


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


def _first_stages(
    read_documents: Callable[[], Iterator[tuple[str, str]]],
) -> list[FirstStage]:
    """The adapters of the First stage, in table order.

    `read_documents` gives each document ID and text. It is read only to build the
    index of our BM25.
    """
    from secondpass.local_bm25 import LocalBm25
    from secondpass.published_run import PublishedBm25

    return [LocalBm25(paths.index_dir(), read_documents), PublishedBm25()]


def _no_documents() -> Iterator[tuple[str, str]]:
    """A check of a Run only builds its record, so it never reads the documents."""
    raise RuntimeError("A check of a Run does not read the documents.")


def _check_run(subset: Subset, name: str, queries: dict[str, str]) -> None:
    """Raise `StaleFileError` if the Run `name` is stale or no command writes it."""
    stages = {stage.name: stage for stage in _first_stages(_no_documents)}
    if name in stages:
        check_first_stage_run(stages[name], subset, queries, CANDIDATE_COUNT)
        return
    raise StaleFileError(
        f"{paths.run_file(subset, name)} is not a Run that this program knows. "
        "Move it out of the folder."
    )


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
    from secondpass.published_run import PublishedRunError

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
                _first_stages(read_documents),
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
    measurements = {
        name: read_measurements(subset, name) for name in evaluation.run_names
    }
    console.print(first_stage_table(evaluation, measurements))
    console.print(f"The runs are in {paths.runs_dir(subset)}.")


def _load_variant(variant: Variant) -> VariantAdapter:
    console.print(f"Loading {variant.name}.")
    return variant.load()


def _make_variant_run_with_progress(
    subset: Subset,
    variant: Variant,
    queries: dict[str, str],
    run: VariantRun,
    run_count: int | None,
) -> float | None:
    """Make the Run of the Variant with a progress bar, and return its cost."""
    from secondpass.config import MissingApiKeyError
    from secondpass.rerank import CallFailedError

    with Progress(console=console) as progress:
        task = progress.add_task(f"Reranking with {variant.name}", total=len(queries))
        try:
            return make_variant_run(
                subset,
                variant,
                queries,
                lambda: _load_variant(variant),
                after_query=lambda: progress.advance(task),
                run=run,
            )
        except (StaleFileError, MissingApiKeyError, InvalidDataError) as err:
            _stop(str(err))
        except CallFailedError as err:
            _stop(
                f"{err} The Call log {run.call_log} "
                f"keeps the finished queries. "
                f"Run {rerank_hint(subset, variant, run_count)} again to resume."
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
        _check_run(subset, variant.first_stage, queries)
        with lock_variant(subset, variant_name):
            _make_runs(subset, variant, queries, run_count)
    except (StaleFileError, InvalidDataError) as err:
        _stop(str(err))


def _make_runs(
    subset: Subset, variant: Variant, queries: dict[str, str], run_count: int | None
) -> None:
    for planned in plan_runs(subset, variant, run_count):
        if planned.completed:
            console.print(
                f"[yellow]Skipped: {planned.run.path} exists. "
                "Delete it to redo.[/yellow]"
            )
            continue
        cost = _make_variant_run_with_progress(
            subset, variant, queries, planned.run, run_count
        )
        console.print(
            f"Wrote {planned.run.path}. Cost of the run: {format_cost(cost)}."
        )


def _evaluation_inputs(subset: Subset) -> tuple[list[Path], dict[str, VariantRun]]:
    """Find the First stage Runs and each Variant's checked, completed Runs."""
    first_stage = [paths.run_file(subset, name) for name in FIRST_STAGE_RUN_NAMES]
    paths_in_order = [path for path in first_stage if path.is_file()]
    # A stray Run file stops `evaluate` with the stale-file message.
    paths_in_order.extend(
        path
        for path in sorted(paths.runs_dir(subset).glob("*.run"))
        if path not in first_stage
    )
    variants = {
        run.id: run
        for name in sorted(VARIANTS)
        for run in completed_runs(subset, VARIANTS[name])
    }
    return paths_in_order, variants


def _read_checked_runs(
    subset: Subset,
    first_stage_paths: list[Path],
    variants: dict[str, VariantRun],
    queries: dict[str, str],
) -> dict[str, Run]:
    """Read each Run after checking its record against the current settings."""
    try:
        for path in first_stage_paths:
            _check_run(subset, path.stem, queries)
    except StaleFileError as err:
        _stop(str(err))
    runs = {path.stem: read_run(path) for path in first_stage_paths}
    for name, variant in variants.items():
        runs[name] = read_run(variant.path)
        for query in queries:
            local = sorted(doc.doc_id for doc in runs[LOCAL_RUN_NAME].get(query, []))
            actual = sorted(doc.doc_id for doc in runs[name].get(query, []))
            if actual != local:
                _stop(f"Run {name}, Query {query}: Candidates differ from local BM25.")
    return runs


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
    from secondpass.document_texts import read_document_texts
    from secondpass.evaluate import RunDetails
    from secondpass.evaluate import evaluate as evaluate_runs
    from secondpass.report import read_report_data, render_report

    try:
        first_stage_paths, variants = _evaluation_inputs(subset)
    except (StaleFileError, InvalidDataError) as err:
        _stop(str(err))
    if not first_stage_paths and not variants:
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
    queries = subset_queries(subset)
    runs = _read_checked_runs(subset, first_stage_paths, variants, queries)
    evaluation = evaluate_runs(
        runs,
        trec_dl.qrels(),
        subset,
        list(queries),
        run_details={
            name: RunDetails(run.variant, run.run_number)
            for name, run in variants.items()
        },
    )

    try:
        data = read_report_data(evaluation, variants, rankings=runs)
    except InvalidDataError as err:
        _stop(str(err))

    out = paths.scores_file(subset)
    evaluation.save(out)
    texts = (
        read_document_texts(paths.document_texts_file(subset, LOCAL_RUN_NAME))
        if variants
        else {}
    )
    print_quality(console, data, queries, texts)
    if data.latency_rows:
        console.print(latency_table(data))
    if bm25_verification:
        console.print(difference_table(evaluation, queries))
    report = paths.report_file(subset)
    report.write_text(render_report(data))
    interactive = paths.interactive_report_file(subset)
    interactive.parent.mkdir(parents=True, exist_ok=True)
    interactive.write_text(render_report(data, interactive=True))
    console.print(f"Wrote {out}.")
    console.print(f"Report: {report.as_uri()}")
    console.print(f"Interactive: {interactive.as_uri()}")
