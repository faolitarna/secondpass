"""Assemble Variant reporting data and render the HTML report."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from math import fsum
from statistics import fmean
from typing import override

from secondpass.call_log import read_call_log, run_cost
from secondpass.comparison import COMPARISON_COUNT, Comparison, Quality, compare
from secondpass.evaluate import NDCG, ORACLE, RECALL, Evaluation
from secondpass.examples import TITLES, Example, select_examples
from secondpass.first_stage import (
    FIRST_STAGE_RUN_NAMES,
    LOCAL_RUN_NAME,
    PUBLISHED_RUN_NAME,
)
from secondpass.latency import (
    LATENCY_COLUMNS,
    LATENCY_NOTE,
    LatencyRow,
    latency_cells,
    latency_of,
    percentiles,
)
from secondpass.runs import Run
from secondpass.variant_measurements import VariantMeasurements
from secondpass.variant_runs import VariantRun
from secondpass.variants import VariantName, is_variant

SIGNIFICANCE_THRESHOLD = 0.05

_METHOD_LABELS = {
    LOCAL_RUN_NAME: "Local BM25",
    PUBLISHED_RUN_NAME: "Published BM25",
    VariantName.local_bge: "BGE reranker",
    VariantName.openrouter_cohere: "Cohere",
    VariantName.openrouter_typesafe_jev: "Jev",
}


@dataclass(frozen=True)
class RunLabel:
    """How the tables and the report name a Run.

    A method is a First stage Run, or all Runs of one Variant. `method` is its full
    ID, such as the Variant name. A Variant Run also has its Run number.
    """

    method: str
    run_number: int | None = None

    @property
    def has_short_name(self) -> bool:
        """Whether the method has a short name apart from its ID."""
        return self.method in _METHOD_LABELS

    @property
    def method_text(self) -> str:
        """The short name of the method, or its ID when it has none."""
        return _METHOD_LABELS.get(self.method, self.method)

    @override
    def __str__(self) -> str:
        if self.run_number is None:
            return self.method_text
        return f"{self.method_text} · run {self.run_number}"


def run_label(evaluation: Evaluation, run_name: str) -> RunLabel:
    """The label of a Run of `evaluation`: a Variant Run gets its Run number."""
    details = evaluation.run_details.get(run_name)
    if details is None:
        return RunLabel(run_name)
    return RunLabel(details.variant, details.run_number)


def _methods(evaluation: Evaluation) -> dict[str, list[str]]:
    """The Run names of each method, in Evaluation order."""
    methods: dict[str, list[str]] = {}
    for name in evaluation.run_names:
        methods.setdefault(run_label(evaluation, name).method, []).append(name)
    return methods


def format_cost(cost: float | None) -> str:
    """A cost in USD as the tables show it."""
    return "unknown" if cost is None else f"${cost:.4f}"


@dataclass(frozen=True)
class QualityRow:
    """Report values for a First stage Run or for a Variant's completed Runs."""

    label: RunLabel
    quality: Quality
    mean: float
    total_cost: float | None
    has_cost_data: bool

    @property
    def cost(self) -> str:
        return format_cost(self.total_cost) if self.has_cost_data else "-"


def _total_cost(
    names: Sequence[str], costs: Mapping[str, float | None]
) -> float | None:
    charges = [costs.get(name) for name in names]
    if None in charges:
        return None
    return fsum(cost for cost in charges if cost is not None)


def _quality_rows(
    evaluation: Evaluation,
    costs: Mapping[str, float | None],
) -> list[QualityRow]:
    return [
        QualityRow(
            RunLabel(method),
            Quality(
                tuple(tuple(evaluation.per_query(run, NDCG).values()) for run in names)
            ),
            fmean(evaluation.mean(run, NDCG) for run in names),
            _total_cost(names, costs),
            any(name in costs for name in names),
        )
        for method, names in _methods(evaluation).items()
    ]


def _span(values: Sequence[float], spec: str) -> str:
    low = format(min(values), spec)
    high = format(max(values), spec)
    return low if low == high else f"{low} to {high}"


@dataclass(frozen=True)
class VariantSummary:
    """Compare one Variant with local BM25 over all completed Runs."""

    label: RunLabel
    change: float
    share: float | None
    mean: float
    cost_per_1000: float | None
    p50: float | None
    p95: float | None
    per_query: tuple[float, ...]
    changes: tuple[float, ...]
    run_means: tuple[float, ...]
    wins: int
    ties: int
    losses: int


@dataclass(frozen=True)
class ReportData:
    """What `evaluate` prints and writes, with each Variant Run's files read once.

    `latency_rows` holds the latency, the measurements and the cost of each Variant
    Run, by its Evaluation name. The quality of each method and the comparisons of
    the methods follow from the Evaluation and the costs.
    """

    evaluation: Evaluation
    latency_rows: tuple[LatencyRow, ...]
    runs: Mapping[str, Run] = field(default_factory=dict)

    @property
    def examples(self) -> tuple[Example | None, ...]:
        return select_examples(self.evaluation, self.runs, self.evaluation.grades)

    @property
    def costs(self) -> dict[str, float | None]:
        """The cost of each Variant Run in USD, `None` when it is unknown."""
        return {row.run_name: row.cost for row in self.latency_rows}

    @cached_property
    def quality_rows(self) -> list[QualityRow]:
        """The quality and the total cost of each method, in Evaluation order."""
        return _quality_rows(self.evaluation, self.costs)

    @cached_property
    def variants(self) -> list[VariantSummary]:
        """Average quality per Query. Pool warm calls but bill cold starts too."""
        evaluation = self.evaluation
        if not evaluation.run_details or LOCAL_RUN_NAME not in evaluation.run_names:
            return []
        baseline = evaluation.per_query(LOCAL_RUN_NAME, NDCG)
        oracle = evaluation.per_query(LOCAL_RUN_NAME, ORACLE)
        headroom = fsum(oracle[q] - score for q, score in baseline.items())
        variants = {details.variant for details in evaluation.run_details.values()}
        methods = _methods(evaluation)
        results = []
        for row in self.quality_rows:
            if row.label.method not in variants:
                continue
            names = methods[row.label.method]
            scores = row.quality.per_query
            changes = tuple(
                score - base
                for score, base in zip(scores, baseline.values(), strict=True)
            )
            change = fsum(changes)
            times = [
                seconds
                for run in self.latency_rows
                if run.run_name in names
                for seconds in run.latency.warm_seconds
            ]
            p50, p95 = percentiles(times)
            rate = None
            if row.total_cost is not None:
                rate = 1000 * row.total_cost / (len(names) * len(scores))
            results.append(
                VariantSummary(
                    row.label,
                    change / len(scores),
                    change / headroom if headroom else None,
                    row.mean,
                    rate,
                    p50,
                    p95,
                    scores,
                    changes,
                    tuple(map(fmean, row.quality.runs)),
                    wins=sum(d > 0 for d in changes),
                    ties=changes.count(0),
                    losses=sum(d < 0 for d in changes),
                )
            )
        return results

    @property
    def findings(self) -> list[tuple[str, str]]:
        """Pair each numerical lead with a statement supported by the available data."""
        rows = self.variants
        if not rows:
            return []
        description = f"change in mean {NDCG} relative to local BM25."
        tests = [
            (p.mean_difference, p.adjusted_p_value)
            for p in self.comparisons
            if p.first == LOCAL_RUN_NAME and p.adjusted_p_value is not None
        ]
        if len(tests) == len(rows):
            better = sum(delta < 0 and p < SIGNIFICANCE_THRESHOLD for delta, p in tests)
            description += f" {better} of {len(rows)} rerankers improved significantly."
        findings = [(_span([r.change for r in rows], "+.3f"), description)]
        shares = [r.share for r in rows if r.share is not None]
        if shares:
            findings.append(
                (_span(shares, ".1%"), "of the gap to the local oracle closed.")
            )
        else:
            findings.append(("No headroom", "Local BM25 already matches the oracle."))
        medians = [r.p50 for r in rows if r.p50 is not None]
        rates = [r.cost_per_1000 for r in rows if r.cost_per_1000 is not None]
        if len(medians) == len(rows):
            description = "median latency."
            if len(rates) == len(rows):
                description += (
                    f" API charges per 1,000 queries were ${_span(rates, '.2f')}."
                )
            findings.append((f"{_span(medians, '.3f')} s", description))
        else:
            wins = _span([r.wins for r in rows], ".0f")
            findings.append(
                (
                    f"{wins} of {len(self.evaluation.query_ids)}",
                    "queries improved over local BM25.",
                )
            )
        return findings

    @cached_property
    def comparisons(self) -> list[Comparison]:
        """The paired comparisons of Local BM25 and the Variants."""
        return compare(
            [
                (row.label.method, row.quality)
                for row in self.quality_rows
                if row.label.method == LOCAL_RUN_NAME or is_variant(row.label.method)
            ]
        )


def read_report_data(
    evaluation: Evaluation,
    runs: Mapping[str, VariantRun],
    *,
    rankings: Mapping[str, Run] | None = None,
) -> ReportData:
    """Read the Call log and the measurements of each Variant Run in `runs` once."""
    rows = []
    for name, run in runs.items():
        attempts = read_call_log(run.call_log)
        measurements = VariantMeasurements.load(run.measurements)
        rows.append(
            LatencyRow(name, latency_of(attempts), measurements, run_cost(attempts))
        )
    return ReportData(evaluation, tuple(rows), rankings or {})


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
    """The terminal and HTML report use the same scores and rounding."""
    evaluation = data.evaluation
    candidates = ScoreTable(
        "Candidate coverage and ranking ceiling",
        ("First stage", RECALL, ORACLE),
        [
            (
                str(run_label(evaluation, name)),
                f"{evaluation.mean(name, RECALL):.3f}",
                f"{evaluation.mean(name, ORACLE):.3f}",
            )
            for name in FIRST_STAGE_RUN_NAMES
            if name in evaluation.run_names
        ],
    )
    improvements = ScoreTable(
        "Improvement over local BM25",
        ("Variant", f"Change in {NDCG}", "Headroom closed"),
        [
            (
                str(row.label),
                f"{row.change:+.3f}",
                "undefined" if row.share is None else f"{row.share:.1%}",
            )
            for row in data.variants
        ],
    )
    return [
        table
        for table in (run_scores(evaluation), candidates, improvements)
        if table.rows
    ]


def example_tables(data: ReportData) -> list[tuple[str, Example | None, str]]:
    result = []
    for title, example in zip(TITLES, data.examples, strict=True):
        summary = "No qualifying example."
        if example:
            label = run_label(data.evaluation, example.run_name)
            summary = (
                f"Query {example.query_id} · {label} · "
                f"BM25 {example.baseline:.3f} · Run {example.score:.3f} · "
                f"Oracle {example.oracle:.3f} · Change {example.improvement:+.3f}"
            )
        result.append((title, example, summary))
    return result


def _fonts() -> str:
    from base64 import b64encode
    from importlib.resources import files

    fonts = files("secondpass").joinpath("templates", "fonts")
    css = ["/*" + fonts.joinpath("OFL.txt").read_text() + "*/"]
    for family in ("Source Serif 4", "Source Sans 3"):
        name = family.lower().replace(" ", "-")
        encoded = b64encode(fonts.joinpath(f"{name}.woff2").read_bytes()).decode()
        css.append(
            f"@font-face{{font-family:'{family}';font-weight:200 900;"
            f"src:url(data:font/woff2;base64,{encoded}) format('woff2')}}"
        )
    return "\n".join(css)


def render_report(data: ReportData, *, interactive: bool = False) -> str:
    """Render quality per method, paired comparisons, and latency per Run."""
    from jinja2 import Environment, PackageLoader, select_autoescape

    from secondpass import bge, cohere, jev
    from secondpass.variants import VARIANTS

    env = Environment(
        loader=PackageLoader("secondpass"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    evaluation = data.evaluation
    rows = data.quality_rows
    comparisons = [
        (RunLabel(pair.first), RunLabel(pair.second), pair) for pair in data.comparisons
    ]
    comparison_groups = (
        (
            "Local BM25 vs rerankers",
            [row for row in comparisons if row[2].first == LOCAL_RUN_NAME],
        ),
        (
            "Reranker vs reranker",
            [row for row in comparisons if row[2].first != LOCAL_RUN_NAME],
        ),
    )
    charts = {}
    scripts = ""
    if data.variants:
        import vl_convert as vlc

        from secondpass.report_charts import chart_specs

        specs = chart_specs(data)
        for key, spec in specs.items():
            svg = "" if interactive else vlc.vegalite_to_svg(spec, allowed_base_urls=[])
            charts[key] = f'<div class="chart" id="chart-{key}">{svg}</div>'
        if interactive:
            scripts = env.get_template("charts.js.j2").render(
                specs=specs,
                bundle=vlc.javascript_bundle("window.vegaEmbed = vegaEmbed;"),
            )
    return env.get_template("report.html.j2").render(
        model_ids={
            VariantName.local_bge: bge.MODEL,
            VariantName.openrouter_cohere: cohere.MODEL,
            VariantName.openrouter_typesafe_jev: jev.MODEL,
        },
        local_methods={name for name, v in VARIANTS.items() if v.torch_device},
        charts=charts,
        scripts=scripts,
        fonts=_fonts(),
        interactive=interactive,
        variants=data.variants,
        findings=data.findings,
        ndcg=NDCG,
        subset=evaluation.subset,
        query_count=len(evaluation.query_ids),
        quality_tables=quality_tables(data),
        examples=example_tables(data) if data.runs else [],
        rows=rows,
        known_methods=[row.label for row in rows if row.label.has_short_name],
        comparison_count=COMPARISON_COUNT,
        threshold=SIGNIFICANCE_THRESHOLD,
        adjusted=any(p.adjusted_p_value is not None for p in data.comparisons),
        comparison_groups=[
            (title, pairs) for title, pairs in comparison_groups if pairs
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
