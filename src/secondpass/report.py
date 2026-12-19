"""Assemble Variant reporting data and render the HTML report."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import override

from secondpass.call_log import read_call_log, run_cost
from secondpass.comparison import COMPARISON_COUNT, Quality, compare
from secondpass.evaluate import NDCG, Evaluation
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.latency import (
    LATENCY_COLUMNS,
    LATENCY_NOTE,
    LatencyRow,
    latency_cells,
    latency_of,
)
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


@dataclass(frozen=True)
class ReportData:
    """What `evaluate` prints and writes, with each Variant Run's files read once.

    `latency_rows` holds the latency, the measurements and the cost of each Variant
    Run, by its Evaluation name.
    """

    evaluation: Evaluation
    latency_rows: tuple[LatencyRow, ...]

    @property
    def costs(self) -> dict[str, float | None]:
        """The cost of each Variant Run in USD, `None` when it is unknown."""
        return {row.run_name: row.cost for row in self.latency_rows}


def read_report_data(
    evaluation: Evaluation, runs: Mapping[str, VariantRun]
) -> ReportData:
    """Read the Call log and the measurements of each Variant Run in `runs` once."""
    rows = []
    for name, run in runs.items():
        attempts = read_call_log(run.call_log)
        measurements = VariantMeasurements.load(run.measurements)
        rows.append(
            LatencyRow(name, latency_of(attempts), measurements, run_cost(attempts))
        )
    return ReportData(evaluation, tuple(rows))


def format_cost(cost: float | None) -> str:
    """A cost in USD as the tables show it."""
    return "unknown" if cost is None else f"${cost:.4f}"


@dataclass(frozen=True)
class _QualityRow:
    """Report values for a First stage Run or for a Variant's completed Runs."""

    label: RunLabel
    quality: Quality
    means: tuple[float, ...]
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
) -> list[_QualityRow]:
    return [
        _QualityRow(
            RunLabel(method),
            Quality(
                tuple(tuple(evaluation.per_query(run, NDCG).values()) for run in names)
            ),
            tuple(
                fmean(evaluation.mean(run, metric) for run in names)
                for metric in evaluation.metrics
            ),
            _total_cost(names, costs),
        )
        for method, names in _methods(evaluation).items()
    ]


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
    rows = _quality_rows(evaluation, data.costs)
    methods = [
        (row.label.method, row.quality)
        for row in rows
        if row.label.method == LOCAL_RUN_NAME or is_variant(row.label.method)
    ]
    comparisons = compare(methods)
    comparison_groups = (
        (
            "Local BM25 vs rerankers",
            [pair for pair in comparisons if pair.first == LOCAL_RUN_NAME],
        ),
        (
            "Reranker vs reranker",
            [pair for pair in comparisons if pair.first != LOCAL_RUN_NAME],
        ),
    )
    return env.get_template("report.html.j2").render(
        subset=evaluation.subset,
        query_count=len(evaluation.query_ids),
        metrics=evaluation.metrics,
        rows=rows,
        method_label=RunLabel,
        known_methods=[
            row.label for row in rows if row.label.method_text != row.label.method
        ],
        comparison_count=COMPARISON_COUNT,
        comparison_groups=[
            (title, pairs) for title, pairs in comparison_groups if pairs
        ],
        latency_columns=(*LATENCY_COLUMNS, "Cost"),
        latency_rows=[
            (
                run_label(evaluation, row.run_name),
                (*latency_cells(row)[1:], format_cost(row.cost)),
            )
            for row in data.latency_rows
        ],
        latency_note=LATENCY_NOTE,
    )
