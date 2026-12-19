"""Assemble Variant reporting data and render the HTML report."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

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
from secondpass.variant_runs import VariantRun, legacy_run
from secondpass.variants import VariantName, is_variant

_METHOD_LABELS = {
    LOCAL_RUN_NAME: "Local BM25",
    PUBLISHED_RUN_NAME: "Published BM25",
    VariantName.local_bge: "BGE reranker",
    VariantName.openrouter_cohere: "Cohere",
    VariantName.openrouter_typesafe_jev: "Jev",
}


def variant_report_data(
    evaluation: Evaluation, runs: Mapping[str, VariantRun] | None = None
) -> tuple[dict[str, float | None], list[LatencyRow]]:
    """Calculate cost and latency from the same attempts in Evaluation order."""
    if runs is None:
        runs = {
            name: legacy_run(evaluation.subset, VariantName(name))
            for name in evaluation.run_names
            if is_variant(name)
        }
    costs: dict[str, float | None] = {}
    rows = []
    for name, run in runs.items():
        attempts = read_call_log(run.call_log)
        costs[name] = run_cost(attempts)
        measurements = VariantMeasurements.load(run.measurements)
        rows.append(
            LatencyRow(run.label, latency_of(attempts), measurements, costs[name])
        )
    return costs, rows


@dataclass(frozen=True)
class _QualityRow:
    """Report values for a First stage Run or for a Variant's completed Runs."""

    name: str
    quality: Quality
    means: tuple[float, ...]
    cost: str


def _total_cost(names: Sequence[str], costs: Mapping[str, float | None]) -> str:
    billed = [costs[name] for name in names if name in costs]
    if not billed:
        return "-"
    if any(cost is None for cost in billed):
        return "unknown"
    return _format_cost(sum(cost for cost in billed if cost is not None))


def _format_cost(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.4f}"


def _quality_rows(
    evaluation: Evaluation,
    costs: Mapping[str, float | None],
) -> list[_QualityRow]:
    groups: dict[str, list[str]] = {}
    for name in evaluation.run_names:
        details = evaluation.run_details.get(name)
        group = details.variant if details else name
        groups.setdefault(group, []).append(name)
    return [
        _QualityRow(
            name,
            Quality(
                tuple(tuple(evaluation.per_query(run, NDCG).values()) for run in names)
            ),
            tuple(
                fmean(evaluation.mean(run, metric) for run in names)
                for metric in evaluation.metrics
            ),
            _total_cost(names, costs),
        )
        for name, names in groups.items()
    ]


def render_report(
    evaluation: Evaluation,
    costs: Mapping[str, float | None],
    latency_rows: Sequence[LatencyRow],
) -> str:
    """Render quality per method, paired comparisons, and latency per Run."""
    from jinja2 import Environment, PackageLoader, select_autoescape

    env = Environment(
        loader=PackageLoader("secondpass"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    rows = _quality_rows(evaluation, costs)
    methods = [
        (row.name, row.quality)
        for row in rows
        if row.name == LOCAL_RUN_NAME or is_variant(row.name)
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
        method_labels={
            row.name: _METHOD_LABELS[row.name]
            for row in rows
            if row.name in _METHOD_LABELS
        },
        comparison_count=COMPARISON_COUNT,
        comparison_groups=[
            (title, pairs) for title, pairs in comparison_groups if pairs
        ],
        latency_columns=(*LATENCY_COLUMNS, "Cost"),
        latency_cells=[
            (*latency_cells(row), _format_cost(row.cost)) for row in latency_rows
        ],
        latency_note=LATENCY_NOTE,
    )
