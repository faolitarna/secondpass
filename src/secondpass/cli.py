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
    LOCAL_RUN_NAME,
    PUBLISHED_RUN_NAME,
    FirstStage,
    FirstStageError,
    check_first_stage_run,
    read_measurements,
    write_first_stage_runs,
)
from secondpass.record import StaleFileError, command_hint
from secondpass.rerank import (
    VariantAdapter,
    check_variant_run,
    has_first_stage_files,
    make_variant_run,
    rerank_hint,
    variant_run_is_current,
)
from secondpass.runs import Run, read_run
from secondpass.subset import subset_queries
from secondpass.tables import (
    difference_table,
    first_stage_table,
    latency_table,
    means_table,
)
from secondpass.variant_runs import (
    VariantRun,
    add_passes,
    completed_runs,
    current_passes,
    legacy_run,
    lock_variant,
    uses_passes,
)
from secondpass.variants import VARIANTS, Variant, VariantName, is_variant

app = typer.Typer(
    help="Measure when reranking pays off: a BM25 first stage and rerankers.",
    no_args_is_help=True,
)
console = Console()
errors = Console(stderr=True)

# See docs/reranker-comparison-design-and-predictions.md,
# section "Pipeline": each Reranker reorders the top 100 Candidates.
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


def _cost_text(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


def _load_variant(variant: Variant) -> VariantAdapter:
    console.print(f"Loading {variant.name}.")
    return variant.load()


def _make_variant_run_with_progress(
    subset: Subset,
    variant: Variant,
    queries: dict[str, str],
    run: VariantRun,
    passes: int | None,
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
                f"Run {rerank_hint(subset, variant, passes)} again to resume."
            )


def _prepare_passes(
    subset: Subset, variant: Variant, passes: int | None
) -> tuple[list[VariantRun], set[VariantRun]]:
    existing = current_passes(subset, variant.name)
    legacy = legacy_run(subset, variant.name)
    keep_legacy = (
        passes is None
        and not uses_passes(subset, variant.name)
        and (legacy.path.is_file() or legacy.call_log.is_file())
    )
    known = [legacy] if keep_legacy else list(existing.values())
    completed = {run for run in known if variant_run_is_current(subset, variant, run)}
    if keep_legacy:
        return known, completed
    count = passes if passes is not None else max(existing, default=1)
    return add_passes(subset, variant.name, existing, count), completed


@app.command()
def rerank(
    subset: SubsetOption = Subset.development,
    variant_name: VariantOption = VariantName.local_bge,
    passes: Annotated[
        int | None, typer.Option(min=1, help="Number of passes in the current set.")
    ] = None,
) -> None:
    """Reorder the candidates of the first stage with one Variant.

    Run the passes in order. Skip completed Runs and resume stopped ones from
    their Call logs. Write each Run file when every Query is done.
    """
    variant = VARIANTS[variant_name]
    if not has_first_stage_files(subset, variant):
        _stop(f"Run {command_hint('retrieve', subset)} first.")
    queries = subset_queries(subset)
    try:
        _check_run(subset, variant.first_stage, queries)
        with lock_variant(subset, variant_name):
            _run_passes(subset, variant, queries, passes)
    except (StaleFileError, InvalidDataError) as err:
        _stop(str(err))


def _run_passes(
    subset: Subset, variant: Variant, queries: dict[str, str], passes: int | None
) -> None:
    runs, completed = _prepare_passes(subset, variant, passes)
    for run in runs:
        if run in completed:
            console.print(
                f"[yellow]Skipped: {run.path} exists. Delete it to redo.[/yellow]"
            )
            continue
        cost = _make_variant_run_with_progress(subset, variant, queries, run, passes)
        console.print(f"Wrote {run.path}. Cost of the run: {_cost_text(cost)}.")


def _evaluation_inputs(subset: Subset) -> tuple[list[Path], dict[str, VariantRun]]:
    """Find the First stage Runs and each Variant's completed Runs in table order."""
    first_stage = [paths.run_file(subset, name) for name in FIRST_STAGE_RUN_NAMES]
    paths_in_order = [path for path in first_stage if path.is_file()]
    # Keep reporting stray Run files with the existing stale-file message.
    paths_in_order.extend(
        path
        for path in sorted(paths.runs_dir(subset).glob("*.run"))
        if path not in first_stage and not is_variant(path.stem)
    )
    variants = {
        run.id: run for name in sorted(VARIANTS) for run in completed_runs(subset, name)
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
        for run in variants.values():
            check_variant_run(subset, VARIANTS[run.variant], run)
    except StaleFileError as err:
        _stop(str(err))
    return {path.stem: read_run(path) for path in first_stage_paths} | {
        name: read_run(run.path) for name, run in variants.items()
    }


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
    from secondpass.report import render_report, variant_report_data

    try:
        first_stage_paths, variants = _evaluation_inputs(subset)
    except InvalidDataError as err:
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
    evaluation = evaluate_runs(runs, trec_dl.qrels(), subset, list(queries))

    try:
        costs, latency_rows = variant_report_data(evaluation, variants)
    except InvalidDataError as err:
        _stop(str(err))

    out = paths.scores_file(subset)
    evaluation.save(out)
    console.print(
        means_table(evaluation, {name: run.label for name, run in variants.items()})
    )
    if latency_rows:
        console.print(latency_table(subset, latency_rows))
    if bm25_verification:
        console.print(difference_table(evaluation, queries))
    report = paths.report_file(subset)
    report.write_text(render_report(evaluation, costs, latency_rows, variants))
    console.print(f"Wrote {out}.")
    console.print(f"Report: {report.as_uri()}")
