"""Write the HTML report: the text and the layout of what `data` calculates."""

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from secondpass.first_stage.retrieve import FIRST_STAGE_RUN_NAMES
from secondpass.report.comparison import COMPARISON_COUNT
from secondpass.report.data import (
    SIGNIFICANCE_THRESHOLD,
    Findings,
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

_GOOD_FITS = {
    VariantName.local_bge: "Data must stay on your machine",
    VariantName.openrouter_cohere: "Cost matters more than latency",
    VariantName.openrouter_typesafe_jev: "Latency matters more than cost",
}

_COUNT_WORDS = {1: "One", 2: "Two", 3: "Three"}


def _quality_cost(row: QualityRow) -> str:
    return format_cost(row.total_cost) if row.has_cost_data else "-"


@dataclass(frozen=True)
class KeyNumber:
    """One number of the key findings, what it measures and who reached it."""

    value: str
    measure: str
    methods: str


def key_numbers(findings: Findings | None) -> list[KeyNumber]:
    """The best quality, latency and API cost, without the unknown ones."""
    if findings is None:
        return []
    several = findings.variant_count > 1
    numbers = [
        (
            findings.quality,
            "{:.3f}",
            f"Highest {NDCG}" if several else NDCG,
        ),
        (
            findings.latency,
            "{:.2f} s",
            "Lowest median latency" if several else "Median latency",
        ),
        (
            findings.api_cost,
            "${:.2f}",
            "Cheapest paid API per 1,000 queries"
            if several
            else "API cost per 1,000 queries",
        ),
    ]
    return [
        KeyNumber(
            template.format(lead.value),
            measure,
            ", ".join(
                _MODEL_LABELS.get(label.method, label.method_text)
                for label in lead.leaders
            ),
        )
        for lead, template, measure in numbers
        if lead is not None
    ]


def significance_summary(findings: Findings | None) -> str:
    """What the significance tests say, empty when they are not available."""
    if findings is None or findings.significant_improvements is None:
        return ""
    improved, count = findings.significant_improvements, findings.variant_count
    who = "Every reranker" if improved == count else f"{improved} of {count} rerankers"
    text = f"{who} scored significantly higher than BM25 ({findings.baseline:.3f})."
    different = findings.significant_reranker_differences
    if different is None:
        return text
    if different == 0:
        return f"{text} The differences between the rerankers are not significant."
    return (
        f"{text} {different} of {findings.reranker_comparisons} comparisons between "
        "rerankers found a significant difference."
    )


@dataclass(frozen=True)
class Option:
    """One row of the conclusion: a method, when it fits and what it measured."""

    name: str
    good_fit: str
    quality: float
    cost_per_1000: float | None
    p50: float | None


@dataclass(frozen=True)
class Conclusion:
    """The options, and the range of the median latency that reranking adds."""

    options: tuple[Option, ...]
    lowest_p50: float
    highest_p50: float


def conclusion(data: ReportData) -> Conclusion | None:
    """The answer to the report's title, `None` when the results do not support it.

    The text of the conclusion is written for one outcome: every reranker is
    significantly better than BM25 and closes more than half of the gap to the
    oracle, no reranker is significantly better than another, Cohere is the cheaper
    API and Jev the faster one. Another outcome needs another text.
    """
    findings = data.findings
    rows = {row.label.method: row for row in data.variants}
    if findings is None or rows.keys() != _GOOD_FITS.keys():
        return None
    fastest = findings.latency.leaders if findings.latency else ()
    cheapest_api = findings.api_cost.leaders if findings.api_cost else ()
    is_supported = (
        findings.significant_improvements == len(rows)
        and findings.significant_reranker_differences == 0
        and all(row.share is not None and row.share > 0.5 for row in rows.values())
        and fastest == (RunLabel(VariantName.openrouter_typesafe_jev),)
        and cheapest_api == (RunLabel(VariantName.openrouter_cohere),)
    )
    if not is_supported:
        return None
    medians = [row.p50 for row in rows.values() if row.p50 is not None]
    baseline = Option(
        "BM25 alone", "No added latency is acceptable", findings.baseline, 0.0, None
    )
    rerankers = (
        Option(
            _MODEL_LABELS[method],
            good_fit,
            rows[method].mean,
            rows[method].cost_per_1000,
            rows[method].p50,
        )
        for method, good_fit in _GOOD_FITS.items()
    )
    return Conclusion((baseline, *rerankers), min(medians), max(medians))


def experiment_month(data: ReportData) -> str:
    """The month of the last Run, empty when no Run has a start time."""
    starts = [
        row.latency.last_started_at
        for row in data.latency_rows
        if row.latency.last_started_at is not None
    ]
    if not starts:
        return ""
    return f"{datetime.fromisoformat(max(starts)):%B %Y}"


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
    label: RunLabel | None
    example: Example | None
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
            result.append(ReportExample(title, None, None, ()))
            continue
        label = run_label(data.evaluation, example.run_name)
        tables = tuple((name, found) for name, found in entries if found)
        result.append(ReportExample(title, label, example, tables))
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
    for family, name, style, weights in (
        ("Source Serif 4", "source-serif-4", "normal", "200 900"),
        ("Source Serif 4", "source-serif-4-italic", "italic", "400"),
        ("Source Sans 3", "source-sans-3", "normal", "200 900"),
        ("Barlow", "barlow", "normal", "800"),
    ):
        encoded = b64encode(fonts.joinpath(f"{name}.woff2").read_bytes()).decode()
        css.append(
            f"@font-face{{font-family:'{family}';font-style:{style};"
            f"font-weight:{weights};"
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
        reranker_count=_COUNT_WORDS.get(len(data.variants), len(data.variants)),
        key_numbers=key_numbers(data.findings),
        conclusion=conclusion(data),
        experiment_month=experiment_month(data),
        significance_summary=significance_summary(data.findings),
        comparison_matrix=data.comparison_matrix,
        ndcg=NDCG,
        baseline_mean=data.local_bm25_mean(NDCG),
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
