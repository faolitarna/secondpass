"""The secondpass command line: one command for each step of the pipeline."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from secondpass import paths
from secondpass.runs import read_run, top_candidates, write_run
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


def _stop(message: str) -> None:
    errors.print(f"[red]{message}[/red]")
    raise typer.Exit(code=1)


def _query_ids(subset: Subset) -> list[str]:
    if subset is Subset.dev:
        return read_subset(paths.SUBSETS_DIR / "dev.txt")
    from secondpass import trec_dl

    return [q for ids in trec_dl.judged_query_ids_by_year().values() for q in ids]


def _exists(path: Path) -> bool:
    if path.exists():
        console.print(f"[yellow]Skipped: {path} exists. Delete it to redo.[/yellow]")
        return True
    return False


@app.command()
def retrieve(
    subset: SubsetOption = Subset.dev,
) -> None:
    """Run the first stage: BM25 selects the candidates for each query.

    For now the BM25 scores come from the Published run: castorini's BM25
    top 100 with k1 = 0.9 and b = 0.4.
    """
    from secondpass import published_run, trec_dl

    run_path = paths.runs_dir(subset) / f"{FIRST_STAGE_RUN}.run"
    passages_path = paths.passages_file(subset)
    if _exists(run_path) and _exists(passages_path):
        return
    query_ids = _query_ids(subset)
    run = top_candidates(published_run.scored_docs(), query_ids, CANDIDATE_COUNT)
    missing = sorted(set(query_ids) - run.keys())
    if missing:
        _stop(f"The Published run has no Candidates for {missing}.")
    write_run(run_path, run, tag=FIRST_STAGE_RUN)
    console.print(f"Wrote {run_path} with {len(run)} queries.")

    doc_ids = {c.doc_id for candidates in run.values() for c in candidates}
    with Progress(console=console) as progress:
        task = progress.add_task("Reading passages", total=trec_dl.COLLECTION_SIZE)
        texts = trec_dl.passages(doc_ids, lambda n: progress.advance(task, n))
    if len(texts) != len(doc_ids):
        _stop(f"{len(doc_ids) - len(texts)} Candidates are not in the collection.")
    passages_path.parent.mkdir(parents=True, exist_ok=True)
    with passages_path.open("w") as f:
        for doc_id, text in sorted(texts.items()):
            f.write(json.dumps({"doc_id": doc_id, "text": text}) + "\n")
    console.print(f"Wrote {passages_path} with {len(texts)} passages.")


@app.command()
def rerank(
    subset: SubsetOption = Subset.dev,
    arm: ArmOption = Arm.bge,
) -> None:
    """Reorder the candidates of the first stage with one reranker arm."""
    from secondpass import bge, trec_dl
    from secondpass.rerank import rerank as rerank_run

    run_path = paths.runs_dir(subset) / f"{arm}.run"
    if _exists(run_path):
        return
    first_stage_path = paths.runs_dir(subset) / f"{FIRST_STAGE_RUN}.run"
    passages_path = paths.passages_file(subset)
    if not first_stage_path.exists() or not passages_path.exists():
        _stop(f"Run `secondpass retrieve --subset {subset}` first.")
    first_stage = read_run(first_stage_path)
    with passages_path.open() as f:
        passages = {r["doc_id"]: r["text"] for r in map(json.loads, f)}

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
    from secondpass.evaluate import MEASURE
    from secondpass.evaluate import evaluate as score_runs

    # The first stage comes first, then the Arms in name order.
    run_paths = sorted(
        paths.runs_dir(subset).glob("*.run"),
        key=lambda p: (p.stem != FIRST_STAGE_RUN, p.stem),
    )
    if not run_paths:
        _stop(f"No run files in {paths.runs_dir(subset)}. Run `retrieve` first.")
    query_ids = _query_ids(subset)
    scores = score_runs(
        {p.stem: read_run(p) for p in run_paths}, trec_dl.qrels(), query_ids
    )

    out = paths.scores_file(subset)
    scored = {"measure": MEASURE, "query_count": len(query_ids), "scores": scores}
    out.write_text(json.dumps(scored, indent=2) + "\n")
    table = Table(title=f"{MEASURE}, {subset} subset, {len(query_ids)} queries")
    table.add_column("Run")
    table.add_column(MEASURE, justify="right")
    for name, value in scores.items():
        table.add_row(name, f"{value:.3f}")
    console.print(table)
    console.print(f"Wrote {out}.")


@app.command()
def report(
    subset: SubsetOption = Subset.dev,
) -> None:
    """Write the HTML report with the tables and charts of the scored runs."""
    from secondpass.report import render_report

    scores_path = paths.scores_file(subset)
    if not scores_path.exists():
        _stop(f"Run `secondpass evaluate --subset {subset}` first.")
    scored = json.loads(scores_path.read_text())
    out = paths.report_file(subset)
    out.write_text(
        render_report(
            scored["scores"], subset=subset, query_count=scored["query_count"]
        )
    )
    console.print(f"Wrote {out}.")
