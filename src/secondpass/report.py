"""The HTML report of an Evaluation."""

from secondpass.evaluate import Evaluation


def render_report(evaluation: Evaluation) -> str:
    """Render one table with the mean of each Metric for each Run."""
    from jinja2 import Environment, PackageLoader, select_autoescape

    env = Environment(
        loader=PackageLoader("secondpass"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    rows = [
        (run, [evaluation.mean(run, metric) for metric in evaluation.metrics])
        for run in evaluation.runs
    ]
    return env.get_template("report.html.j2").render(
        subset=evaluation.subset,
        query_count=len(evaluation.query_ids),
        metrics=evaluation.metrics,
        rows=rows,
    )
