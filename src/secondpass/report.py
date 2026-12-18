"""Assemble Variant reporting data and render the HTML report."""

from collections.abc import Mapping, Sequence

from secondpass import paths
from secondpass.call_log import read_call_log, run_cost
from secondpass.evaluate import Evaluation
from secondpass.latency import (
    LATENCY_COLUMNS,
    LATENCY_NOTE,
    LatencyRow,
    latency_cells,
    latency_of,
)
from secondpass.variant_measurements import read_variant_measurements
from secondpass.variants import is_variant


def variant_report_data(
    evaluation: Evaluation,
) -> tuple[dict[str, float | None], list[LatencyRow]]:
    """Calculate cost and latency from the same attempts in Evaluation order."""
    costs: dict[str, float | None] = {}
    rows = []
    for name in evaluation.run_names:
        if not is_variant(name):
            continue
        attempts = read_call_log(paths.call_log_file(evaluation.subset, name))
        costs[name] = run_cost(attempts)
        measurements = read_variant_measurements(evaluation.subset, name)
        rows.append(LatencyRow(name, latency_of(attempts), measurements))
    return costs, rows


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
