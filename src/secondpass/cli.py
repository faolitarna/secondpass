"""The secondpass command line: one command for each step of the pipeline."""

import typer
from rich.console import Console

app = typer.Typer(
    help="Measure when reranking pays off: a BM25 first stage and three rerankers.",
    no_args_is_help=True,
)
errors = Console(stderr=True)


def _not_built(issue: int) -> None:
    errors.print(f"[red]This step is not built yet, see #{issue}.[/red]")
    raise typer.Exit(code=1)


@app.command()
def retrieve() -> None:
    """Run the first stage: BM25 selects the candidates for each query."""
    _not_built(9)


@app.command()
def rerank() -> None:
    """Reorder the candidates of the first stage with one reranker arm."""
    _not_built(9)


@app.command()
def evaluate() -> None:
    """Score each run against the qrels: nDCG@10 and the other metrics."""
    _not_built(9)


@app.command()
def report() -> None:
    """Write the HTML report with the tables and charts of the scored runs."""
    _not_built(9)
