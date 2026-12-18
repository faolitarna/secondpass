"""The HTML report of an Evaluation."""

from collections.abc import Mapping, Sequence

from secondpass.evaluate import Evaluation
from secondpass.latency import LATENCY_COLUMNS, LATENCY_NOTE, LatencyRow, latency_cells


def render_report(
    evaluation: Evaluation,
    costs: Mapping[str, float | None],
    latency_rows: Sequence[LatencyRow],
) -> str:
    """Render a table with the mean of each Metric and the cost, for each Run.

    `costs` holds the cost in USD of each Variant Run, `None` if it is unknown. A Run
    that is not in `costs`, such as a First stage Run, shows no cost. A second table
    shows the latency of each Variant Run in `latency_rows`, and is left out when
    there are none.
    """
    from jinja2 import Environment, PackageLoader, select_autoescape

    env = Environment(
        loader=PackageLoader("secondpass"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    rows = [
        (run_name, [evaluation.mean(run_name, metric) for metric in evaluation.metrics])
        for run_name in evaluation.run_names
    ]
    return env.get_template("report.html.j2").render(
        subset=evaluation.subset,
        query_count=len(evaluation.query_ids),
        metrics=evaluation.metrics,
        rows=rows,
        costs=costs,
        latency_columns=LATENCY_COLUMNS,
        latency_cells=[latency_cells(row) for row in latency_rows],
        latency_note=LATENCY_NOTE,
    )
