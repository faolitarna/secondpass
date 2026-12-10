"""The HTML report of the scored Runs."""

from collections.abc import Mapping

from secondpass.evaluate import MEASURE


def render_report(scores: Mapping[str, float], subset: str, query_count: int) -> str:
    """Render one table with the score of each Run."""
    from jinja2 import Environment, PackageLoader, select_autoescape

    env = Environment(
        loader=PackageLoader("secondpass"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    return env.get_template("report.html.j2").render(
        scores=scores, subset=subset, query_count=query_count, measure=MEASURE
    )
