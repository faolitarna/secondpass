"""The HTML report of an Evaluation."""

from collections.abc import Mapping

from secondpass.evaluate import Evaluation


def render_report(evaluation: Evaluation, costs: Mapping[str, float | None]) -> str:
    """Render one table with the mean of each Metric and the cost, for each Run.

    `costs` holds the cost in USD of each Variant Run, `None` if it is unknown. A Run
    that is not in `costs`, such as a First stage Run, shows no cost.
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
    )
