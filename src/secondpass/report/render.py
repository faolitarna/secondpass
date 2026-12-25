"""Write the HTML report: the text and the layout of what `data` calculates."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from secondpass.first_stage.retrieve import FIRST_STAGE_RUN_NAMES, LOCAL_RUN_NAME
from secondpass.report.comparison import COMPARISON_COUNT
from secondpass.report.data import (
    SIGNIFICANCE_THRESHOLD,
    Findings,
    LatencyLead,
    QualityRow,
    ReportData,
    RunLabel,
    run_label,
)
from secondpass.report.evaluate import NDCG, ORACLE, RECALL, Evaluation
from secondpass.report.examples import Example
from secondpass.report.latency import LATENCY_COLUMNS, LATENCY_NOTE, latency_cells
from secondpass.variants.call_log import format_cost
from secondpass.variants.catalog import VARIANTS, VariantName

if TYPE_CHECKING:
    from jinja2 import Environment

_MODEL_LABELS = {
    VariantName.local_bge: "BGE Reranker v2 M3",
    VariantName.openrouter_cohere: "Cohere Rerank 5 Pro",
    VariantName.openrouter_typesafe_jev: "TypeSafe Jev 1.14",
}


def _quality_cost(row: QualityRow) -> str:
    return format_cost(row.total_cost) if row.has_cost_data else "-"


def _span(values: Sequence[float], spec: str) -> str:
    low = format(min(values), spec)
    high = format(max(values), spec)
    return low if low == high else f"{low} to {high}"


def _latency_text(lead: LatencyLead, variant_count: int) -> tuple[str, str]:
    value = f"{lead.median:.3f} s"
    if len(lead.fastest) > 1:
        return value, f"{len(lead.fastest)} rerankers shared the fastest median."
    title = lead.fastest[0].method_text
    if variant_count == 1:
        description = "median latency."
        if lead.cost_per_1000 is not None:
            description += (
                f" API charges per 1,000 queries were ${lead.cost_per_1000:.2f}."
            )
        return value, description
    description = f"{title} had the fastest median latency."
    if lead.cheaper_api is not None:
        description += (
            f" {lead.cheaper_api.method_text} had lower API charges than {title}."
        )
    return value, description


def _reranker_difference_text(findings: Findings) -> str:
    different = findings.significant_reranker_differences
    if different is None:
        return ""
    if different == 0:
        return " The differences between the rerankers are not significant."
    return (
        f" {different} of {findings.reranker_comparisons} comparisons between "
        "rerankers found a significant difference."
    )


def finding_texts(findings: Findings | None) -> list[tuple[str, str]]:
    """Each key finding as its value and the statement that the data supports."""
    if findings is None:
        return []
    variant_count = findings.variant_count
    description = f"change in mean {NDCG} relative to local BM25."
    improved = findings.significant_improvements
    if improved is not None:
        if improved == variant_count:
            description += " Every reranker improved significantly."
        else:
            description += (
                f" {improved} of {variant_count} rerankers improved significantly."
            )
    description += _reranker_difference_text(findings)
    texts = [(_span(findings.changes, "+.3f"), description)]
    if findings.headroom_shares:
        texts.append(
            (
                _span(findings.headroom_shares, ".1%"),
                "of the gap to the best possible order was closed.",
            )
        )
    else:
        texts.append(("No headroom", "Local BM25 already matches the oracle."))
    if findings.latency is not None:
        texts.append(_latency_text(findings.latency, variant_count))
    else:
        texts.append(
            (
                f"{_span(findings.wins, '.0f')} of {findings.query_count}",
                "queries improved over local BM25.",
            )
        )
    return texts


@dataclass(frozen=True)
class ScoreTable:
    title: str
    columns: tuple[str, ...]
    rows: list[tuple[str, ...]]


def run_scores(evaluation: Evaluation) -> ScoreTable:
    return ScoreTable(
        f"Means, {evaluation.subset} subset, {len(evaluation.query_ids)} queries",
        ("Run", *evaluation.metrics),
        [
            (
                str(run_label(evaluation, name)),
                *(
                    f"{evaluation.mean(name, metric):.3f}"
                    for metric in evaluation.metrics
                ),
            )
            for name in evaluation.run_names
        ],
    )


def quality_tables(data: ReportData) -> list[ScoreTable]:
    """The Run means and, when First stage Runs exist, their Candidate coverage."""
    evaluation = data.evaluation
    candidates = ScoreTable(
        "Candidate coverage and ranking ceiling",
        ("First stage", RECALL, ORACLE),
        [
            (
                str(run_label(evaluation, name)),
                f"{evaluation.mean(name, RECALL):.1%}",
                f"{evaluation.mean(name, ORACLE):.3f}",
            )
            for name in FIRST_STAGE_RUN_NAMES
            if name in evaluation.run_names
        ],
    )
    return [table for table in (run_scores(evaluation), candidates) if table.rows]


@dataclass(frozen=True)
class ReportExample:
    """One Query and Run in the report, with a table for each title it fills."""

    title: str
    summary: str
    tables: tuple[tuple[str, Example], ...]


def report_examples(data: ReportData) -> list[ReportExample]:
    """Show an Example once when the same Query and Run fill several titles."""
    result = []
    for entries in data.example_groups:
        title = ", also ".join(
            [entries[0][0], *(name.lower() for name, _ in entries[1:])]
        )
        example = entries[0][1]
        if example is None:
            result.append(ReportExample(title, "No qualifying example.", ()))
            continue
        label = run_label(data.evaluation, example.run_name)
        summary = (
            f"Query {example.query_id} · {label} · BM25 {example.baseline:.3f}"
            f" → {example.score:.3f} · oracle {example.oracle:.3f}"
        )
        tables = tuple((name, found) for name, found in entries if found)
        result.append(ReportExample(title, summary, tables))
    return result


def _example_answer(data: ReportData) -> str:
    return " ".join(
        f"One document {'rose' if move.rose else 'fell'} from rank "
        f"{move.from_rank} to {move.to_rank}."
        for move in data.largest_moves
    )


def _fonts() -> str:
    from base64 import b64encode
    from importlib.resources import files

    fonts = files("secondpass.report").joinpath("templates", "fonts")
    css = ["/*" + fonts.joinpath("OFL.txt").read_text() + "*/"]
    for family in ("Source Serif 4", "Source Sans 3"):
        name = family.lower().replace(" ", "-")
        encoded = b64encode(fonts.joinpath(f"{name}.woff2").read_bytes()).decode()
        css.append(
            f"@font-face{{font-family:'{family}';font-weight:200 900;"
            f"src:url(data:font/woff2;base64,{encoded}) format('woff2')}}"
        )
    return "\n".join(css)


def _charts(
    data: ReportData, env: Environment, *, interactive: bool
) -> tuple[dict[str, str], str]:
    """The chart elements, and for the interactive report the script that draws them."""
    if not data.variants:
        return {}, ""
    from html import escape

    import vl_convert as vlc

    from secondpass.report.charts import chart_descriptions, chart_specs

    specs = chart_specs(data)
    descriptions = chart_descriptions(data)
    charts = {}
    for key, spec in specs.items():
        svg = "" if interactive else vlc.vegalite_to_svg(spec, allowed_base_urls=[])
        # The label sits outside the chart, because vega-embed rewrites the
        # role and label of the element that it draws into.
        charts[key] = (
            f'<div role="img" aria-label="{escape(descriptions[key])}">'
            f'<div class="chart" id="chart-{key}">{svg}</div></div>'
        )
    if not interactive:
        return charts, ""
    scripts = env.get_template("charts.js.j2").render(
        specs=specs,
        bundle=vlc.javascript_bundle("window.vegaEmbed = vegaEmbed;"),
    )
    return charts, scripts


def render_report(data: ReportData, *, interactive: bool = False) -> str:
    """Render quality per method, paired comparisons, and latency per Run."""
    from jinja2 import Environment, PackageLoader, select_autoescape

    from secondpass.report.charts import variant_color
    from secondpass.variants import bge, cohere, jev

    env = Environment(
        loader=PackageLoader("secondpass.report"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    evaluation = data.evaluation
    rows = data.quality_rows
    score_tables = quality_tables(data)
    has_examples = bool(data.runs) and bool(data.examples)
    comparison_groups = (
        ("Local BM25 vs rerankers", data.bm25_comparisons),
        ("Reranker vs reranker", data.reranker_comparisons),
    )
    charts, scripts = _charts(data, env, interactive=interactive)
    return env.get_template("report.html.j2").render(
        model_ids={
            VariantName.local_bge: bge.MODEL,
            VariantName.openrouter_cohere: cohere.MODEL,
            VariantName.openrouter_typesafe_jev: jev.MODEL,
        },
        model_labels=_MODEL_LABELS,
        variant_color=variant_color,
        decision_model_variant=VariantName.openrouter_typesafe_jev,
        local_methods={name for name, v in VARIANTS.items() if v.torch_device},
        charts=charts,
        scripts=scripts,
        fonts=_fonts(),
        interactive=interactive,
        variants=data.variants,
        findings=finding_texts(data.findings),
        ndcg=NDCG,
        baseline_mean=data.local_bm25_mean(NDCG),
        baseline_method=LOCAL_RUN_NAME,
        local_recall=data.local_bm25_mean(RECALL),
        local_oracle=data.local_bm25_mean(ORACLE),
        subset=evaluation.subset,
        query_count=len(evaluation.query_ids),
        quality_tables=score_tables,
        candidate_table=next(
            (table for table in score_tables if RECALL in table.columns), None
        ),
        examples=report_examples(data) if has_examples else [],
        example_answer=_example_answer(data) if has_examples else "",
        rows=rows,
        quality_cost=_quality_cost,
        known_methods=[row.label for row in rows if row.label.has_short_name],
        comparison_count=COMPARISON_COUNT,
        threshold=SIGNIFICANCE_THRESHOLD,
        adjusted=data.has_adjusted_p_values,
        baseline_wins=data.significant_improvements,
        variant_differences=data.significant_reranker_differences,
        comparison_groups=[
            (
                title,
                [(RunLabel(pair.first), RunLabel(pair.second), pair) for pair in pairs],
            )
            for title, pairs in comparison_groups
            if pairs
        ],
        latency_columns=(*LATENCY_COLUMNS, "Cost"),
        latency_rows=[
            (
                run_label(evaluation, row.run_name),
                (*latency_cells(row), format_cost(row.cost)),
            )
            for row in data.latency_rows
        ],
        latency_note=LATENCY_NOTE,
    )
