"""The secondpass command line: one command for each step of the pipeline."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from secondpass import paths
from secondpass.passages import read_passages, write_passages
from secondpass.runs import Run, read_run, top_candidates, write_run
from secondpass.subset import read_subset

app = typer.Typer(
    help="Measure when reranking pays off: a BM25 first stage and three rerankers.",
    no_args_is_help=True,
)
console = Console()
errors = Console(stderr=True)

# Settled in AGENTS.md: each Reranker reorders the top 100 Candidates.
CANDIDATE_COUNT = 100
FIRST_STAGE_RUN = "bm25-published"


class Subset(StrEnum):
    """The Queries a command works on."""

    dev = "dev"
    all = "all"


class Arm(StrEnum):
    """The Reranker settings that `rerank` can run."""

    bge = "bge"


SUBSET_HELP = "dev: the 10 queries of subsets/dev.txt. all: the 97 judged queries."
SubsetOption = Annotated[Subset, typer.Option(help=SUBSET_HELP)]
ArmOption = Annotated[Arm, typer.Option(help="The Reranker to run.")]


def _stop(message: str) -> NoReturn:
    errors.print(f"[red]{message}[/red]")
    raise typer.Exit(code=1)


def _query_ids(subset: Subset) -> list[str]:
    if subset is Subset.dev:
        return read_subset(paths.subset_file(subset))
    from secondpass import trec_dl

    return [q for ids in trec_dl.judged_query_ids_by_year().values() for q in ids]


def _skip_existing(path: Path) -> bool:
    """Print a skip message and return True if the output at `path` exists."""
    if path.exists():
        console.print(f"[yellow]Skipped: {path} exists. Delete it to redo.[/yellow]")
        return True
    return False


def _first_stage_run(subset: Subset) -> Run:
    """Select the top Candidates of each Query from the Published run."""
    from secondpass import published_run

    query_ids = _query_ids(subset)
    try:
        run = top_candidates(published_run.scored_docs(), query_ids, CANDIDATE_COUNT)
    except published_run.PublishedRunError as err:
        _stop(str(err))
    missing = sorted(set(query_ids) - run.keys())
    if missing:
        _stop(f"The Published run has no Candidates for {missing}.")
    return run


@app.command()
def retrieve(
    subset: SubsetOption = Subset.dev,
) -> None:
    """Run the first stage: BM25 selects the candidates for each query.

    For now the BM25 scores come from the Published run: castorini's BM25
    top 100 with k1 = 0.9 and b = 0.4.
    """
    from secondpass import trec_dl

    # Each output is skipped on its own, so a missing passages file is
    # rebuilt from the existing run file.
    run_path = paths.run_file(subset, FIRST_STAGE_RUN)
    if _skip_existing(run_path):
        run = read_run(run_path)
    else:
        run = _first_stage_run(subset)
        write_run(run_path, run, tag=FIRST_STAGE_RUN)
        console.print(f"Wrote {run_path} with {len(run)} queries.")

    passages_path = paths.passages_file(subset)
    if _skip_existing(passages_path):
        return
    doc_ids = {c.doc_id for candidates in run.values() for c in candidates}
    with Progress(console=console) as progress:
        task = progress.add_task("Reading passages", total=trec_dl.COLLECTION_SIZE)
        texts = trec_dl.passages(doc_ids, lambda n: progress.advance(task, n))
    if len(texts) != len(doc_ids):
        _stop(f"{len(doc_ids) - len(texts)} Candidates are not in the collection.")
    write_passages(passages_path, texts)
    console.print(f"Wrote {passages_path} with {len(texts)} passages.")


@app.command()
def rerank(
    subset: SubsetOption = Subset.dev,
    arm: ArmOption = Arm.bge,
) -> None:
    """Reorder the candidates of the first stage with one reranker arm."""
    from secondpass import bge, trec_dl
    from secondpass.rerank import rerank as rerank_run

    run_path = paths.run_file(subset, arm)
    if _skip_existing(run_path):
        return
    first_stage_path = paths.run_file(subset, FIRST_STAGE_RUN)
    passages_path = paths.passages_file(subset)
    if not first_stage_path.exists() or not passages_path.exists():
        _stop(f"Run `secondpass retrieve --subset {subset}` first.")
    first_stage = read_run(first_stage_path)
    passages = read_passages(passages_path)

    console.print(f"Loading {bge.MODEL} on {bge.device()}.")
    score = bge.load_scorer()
    with Progress(console=console) as progress:
        task = progress.add_task(f"Reranking with {arm}", total=len(first_stage))
        run = rerank_run(
            first_stage,
            trec_dl.queries(),
            passages,
            score,
            after_query=lambda: progress.advance(task),
        )
    write_run(run_path, run, tag=str(arm))
    console.print(f"Wrote {run_path}.")


@app.command()
def evaluate(
    subset: SubsetOption = Subset.dev,
) -> None:
    """Score each run against the qrels: nDCG@10 and the other metrics."""
    from secondpass import trec_dl
    from secondpass.evaluate import evaluate as evaluate_runs

    # The first stage comes first, then the Arms in name order.
    run_paths = sorted(
        paths.runs_dir(subset).glob("*.run"),
        key=lambda p: (p.stem != FIRST_STAGE_RUN, p.stem),
    )
    if not run_paths:
        _stop(f"No run files in {paths.runs_dir(subset)}. Run `retrieve` first.")
    query_ids = _query_ids(subset)
    evaluation = evaluate_runs(
        {p.stem: read_run(p) for p in run_paths}, trec_dl.qrels(), subset, query_ids
    )

    out = paths.scores_file(subset)
    evaluation.save(out)
    table = Table(title=f"Means, {subset} subset, {len(query_ids)} queries")
    table.add_column("Run")
    for metric in evaluation.metrics:
        table.add_column(metric, justify="right")
    for run in evaluation.runs:
        means = [evaluation.mean(run, m) for m in evaluation.metrics]
        table.add_row(run, *(f"{value:.3f}" for value in means))
    console.print(table)
    console.print(f"Wrote {out}.")


@app.command()
def report(
    subset: SubsetOption = Subset.dev,
) -> None:
    """Write the HTML report with the tables and charts of the scored runs."""
    from secondpass.evaluate import Evaluation
    from secondpass.report import render_report

    scores_path = paths.scores_file(subset)
    if not scores_path.exists():
        _stop(f"Run `secondpass evaluate --subset {subset}` first.")
    evaluation = Evaluation.load(scores_path)
    if evaluation.subset != subset:
        _stop(f"{scores_path} holds the {evaluation.subset} subset, not {subset}.")
    out = paths.report_file(subset)
    out.write_text(render_report(evaluation))
    console.print(f"Wrote {out}.")
