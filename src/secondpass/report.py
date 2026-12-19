"""Assemble Variant reporting data and render the HTML report."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import fsum
from statistics import fmean
from typing import override

from secondpass.call_log import read_call_log, run_cost
from secondpass.comparison import COMPARISON_COUNT, Comparison, Quality, compare
from secondpass.evaluate import NDCG, ORACLE, RECALL, Evaluation
from secondpass.examples import TITLES, Example, select_examples
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.latency import (
    LATENCY_COLUMNS,
    LATENCY_NOTE,
    LatencyRow,
    latency_cells,
    latency_of,
)
from secondpass.runs import Run
from secondpass.variant_measurements import VariantMeasurements
from secondpass.variant_runs import VariantRun
from secondpass.variants import VariantName, is_variant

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
    cost: str


def _total_cost(names: Sequence[str], costs: Mapping[str, float | None]) -> str:
    billed = [costs[name] for name in names if name in costs]
    if not billed:
        return "-"
    if any(cost is None for cost in billed):
        return "unknown"
    return format_cost(sum(cost for cost in billed if cost is not None))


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
        )
        for method, names in _methods(evaluation).items()
    ]


@dataclass(frozen=True)
class Improvement:
    label: RunLabel
    change: float
    share: float | None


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
    grades: Mapping[tuple[str, str], int] = field(default_factory=dict)

    @property
    def examples(self) -> tuple[Example | None, ...]:
        return select_examples(self.evaluation, self.runs, self.grades)

    @property
    def costs(self) -> dict[str, float | None]:
        """The cost of each Variant Run in USD, `None` when it is unknown."""
        return {row.run_name: row.cost for row in self.latency_rows}

    @property
    def quality_rows(self) -> list[QualityRow]:
        """The quality and the total cost of each method, in Evaluation order."""
        return _quality_rows(self.evaluation, self.costs)

    @property
    def improvements(self) -> list[Improvement]:
        """Average completed Runs within each Query before comparing to local BM25."""
        evaluation = self.evaluation
        if not evaluation.run_details or LOCAL_RUN_NAME not in evaluation.run_names:
            return []
        baseline = evaluation.per_query(LOCAL_RUN_NAME, NDCG)
        oracle = evaluation.per_query(LOCAL_RUN_NAME, ORACLE)
        headroom = fsum(oracle[q] - score for q, score in baseline.items())
        variants = {details.variant for details in evaluation.run_details.values()}
        results = []
        for row in self.quality_rows:
            if row.label.method in variants:
                change = fsum(
                    score - local
                    for score, local in zip(
                        row.quality.per_query, baseline.values(), strict=True
                    )
                )
                results.append(
                    Improvement(
                        row.label,
                        change / len(baseline),
                        change / headroom if headroom else None,
                    )
                )
        return results

    @property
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
    grades: Mapping[tuple[str, str], int] | None = None,
) -> ReportData:
    """Read the Call log and the measurements of each Variant Run in `runs` once."""
    rows = []
    for name, run in runs.items():
        attempts = read_call_log(run.call_log)
        measurements = VariantMeasurements.load(run.measurements)
        rows.append(
            LatencyRow(name, latency_of(attempts), measurements, run_cost(attempts))
        )
    return ReportData(evaluation, tuple(rows), rankings or {}, grades or {})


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
            for name in (LOCAL_RUN_NAME, PUBLISHED_RUN_NAME)
            if name in evaluation.run_names
        ],
    )
    improvements = ScoreTable(
        "Improvement over local BM25",
        ("Variant", "Change in nDCG@10", "Headroom closed"),
        [
            (
                str(row.label),
                f"{row.change:+.3f}",
                "undefined" if row.share is None else f"{row.share:.1%}",
            )
            for row in data.improvements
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


def render_report(data: ReportData) -> str:
    """Render quality per method, paired comparisons, and latency per Run."""
    from jinja2 import Environment, PackageLoader, select_autoescape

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
    return env.get_template("report.html.j2").render(
        subset=evaluation.subset,
        query_count=len(evaluation.query_ids),
        quality_tables=quality_tables(data),
        examples=example_tables(data) if data.runs else [],
        rows=rows,
        known_methods=[row.label for row in rows if row.label.has_short_name],
        comparison_count=COMPARISON_COUNT,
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
