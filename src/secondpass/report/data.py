"""Calculate what the report shows: numbers, facts and Run labels.

No sentences and no number formats: `render` writes those.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from math import fsum
from statistics import fmean
from typing import override

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.report.comparison import Comparison, Quality, compare
from secondpass.report.evaluate import NDCG, ORACLE, Evaluation
from secondpass.report.examples import TITLES, Example, select_examples
from secondpass.report.latency import LatencyRow, latency_of, percentiles
from secondpass.shared.runs import Run
from secondpass.variants.call_log import read_call_log, run_cost
from secondpass.variants.catalog import VARIANTS, VariantName, is_variant
from secondpass.variants.measurements import VariantMeasurements
from secondpass.variants.runs import VariantRun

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
    """How the report and its charts name a Run.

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


@dataclass(frozen=True)
class QualityRow:
    """Report values for a First stage Run or for a Variant's completed Runs.

    `total_cost` is `None` when a cost is unknown. `has_cost_data` says whether a
    Run of the method has a cost entry at all.
    """

    label: RunLabel
    quality: Quality
    mean: float
    total_cost: float | None
    has_cost_data: bool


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
class Lead:
    """The best value that a Variant reached, and every Variant that reached it."""

    value: float
    leaders: tuple[RunLabel, ...]


@dataclass(frozen=True)
class Findings:
    """The facts behind the key findings of the report.

    `latency` is the fastest median latency. It is `None` unless every Variant has
    one. `api_cost` is the lowest API charge per 1,000 Queries. It is `None` unless
    every API Variant has a known charge.
    `significant_improvements` counts the Variants that beat local BM25
    significantly. It is `None` unless every Variant has an adjusted p-value.
    `significant_reranker_differences` counts the comparisons of two Variants
    that show a significant difference, out of `reranker_comparisons`. It is
    `None` unless every such comparison has an adjusted p-value.
    """

    variant_count: int
    baseline: float
    quality: Lead
    latency: Lead | None
    api_cost: Lead | None
    significant_improvements: int | None
    significant_reranker_differences: int | None
    reranker_comparisons: int


def _lead(
    values: Sequence[tuple[float | None, RunLabel]],
    best: Callable[[Iterable[float]], float],
) -> Lead | None:
    """The best of `values`, `None` when there are none or one is unknown."""
    known = [(value, label) for value, label in values if value is not None]
    if not known or len(known) != len(values):
        return None
    best_value = best(value for value, _ in known)
    leaders = tuple(label for value, label in known if value == best_value)
    return Lead(best_value, leaders)


def _is_significant(adjusted_p_value: float | None) -> bool:
    return adjusted_p_value is not None and adjusted_p_value < SIGNIFICANCE_THRESHOLD


@dataclass(frozen=True)
class ComparisonCell:
    """The mean difference of the row method minus the column method."""

    difference: float
    adjusted_p_value: float | None

    @property
    def is_significant(self) -> bool:
        return _is_significant(self.adjusted_p_value)


@dataclass(frozen=True)
class RankMove:
    """The largest rank change of a Document in an Example."""

    rose: bool
    from_rank: int
    to_rank: int


ExampleGroup = tuple[tuple[str, Example | None], ...]
"""The titles that one Query and Run fill, each with its Example."""


@dataclass(frozen=True)
class ReportData:
    """What `evaluate` writes, with each Variant Run's files read once.

    `latency_rows` holds the latency, the measurements and the cost of each Variant
    Run, by its Evaluation name. The quality of each method and the comparisons of
    the methods follow from the Evaluation and the costs.
    """

    evaluation: Evaluation
    latency_rows: tuple[LatencyRow, ...]
    runs: Mapping[str, Run] = field(default_factory=dict)

    @cached_property
    def examples(self) -> tuple[Example | None, ...]:
        return select_examples(self.evaluation, self.runs, self.evaluation.grades)

    @property
    def example_groups(self) -> list[ExampleGroup]:
        """The Examples, once for each Query and Run, with every title it fills."""
        merged: dict[tuple[str, str] | str, list[tuple[str, Example | None]]] = {}
        for title, example in zip(TITLES, self.examples, strict=True):
            key = (example.query_id, example.run_name) if example else title
            merged.setdefault(key, []).append((title, example))
        return [tuple(entries) for entries in merged.values()]

    @property
    def largest_moves(self) -> tuple[RankMove, ...]:
        """The largest rise in the improvement Example and the largest fall in the
        regression Example."""
        moves = []
        for example, direction in zip(self.examples[:2], (1, -1), strict=True):
            if example is None:
                continue
            moved = max(
                example.documents,
                key=lambda doc: (doc.baseline_rank - doc.run_rank) * direction,
                default=None,
            )
            if moved and (moved.baseline_rank - moved.run_rank) * direction > 0:
                moves.append(
                    RankMove(direction > 0, moved.baseline_rank, moved.run_rank)
                )
        return tuple(moves)

    @property
    def costs(self) -> dict[str, float | None]:
        """The cost of each Variant Run in USD, `None` when it is unknown."""
        return {row.run_name: row.cost for row in self.latency_rows}

    def local_bm25_mean(self, metric: str) -> float | None:
        """The mean of `metric` for local BM25, `None` without its Run."""
        if LOCAL_RUN_NAME not in self.evaluation.run_names:
            return None
        return self.evaluation.mean(LOCAL_RUN_NAME, metric)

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

    @property
    def bm25_comparisons(self) -> list[Comparison]:
        """The comparisons of local BM25 with each Variant."""
        return [pair for pair in self.comparisons if pair.first == LOCAL_RUN_NAME]

    @property
    def reranker_comparisons(self) -> list[Comparison]:
        """The comparisons of two Variants."""
        return [pair for pair in self.comparisons if pair.first != LOCAL_RUN_NAME]

    @property
    def has_adjusted_p_values(self) -> bool:
        return any(pair.adjusted_p_value is not None for pair in self.comparisons)

    @property
    def significant_comparisons(self) -> list[Comparison]:
        """The comparisons below the significance threshold after adjustment."""
        return [
            pair for pair in self.comparisons if _is_significant(pair.adjusted_p_value)
        ]

    @property
    def significant_improvements(self) -> int:
        """How many Variants beat local BM25 significantly."""
        return sum(
            pair.first == LOCAL_RUN_NAME and pair.mean_difference < 0
            for pair in self.significant_comparisons
        )

    @property
    def significant_reranker_differences(self) -> int:
        """How many comparisons of two Variants show a significant difference."""
        return sum(
            pair.first != LOCAL_RUN_NAME for pair in self.significant_comparisons
        )

    @property
    def comparison_matrix(self) -> list[tuple[RunLabel, list[ComparisonCell | None]]]:
        """Each compared method against each other one, `None` against itself."""
        cells: dict[tuple[str, str], ComparisonCell] = {}
        methods: dict[str, None] = {}
        for pair in self.comparisons:
            methods |= {pair.first: None, pair.second: None}
            p_value = pair.adjusted_p_value
            cells[pair.first, pair.second] = ComparisonCell(
                pair.mean_difference, p_value
            )
            cells[pair.second, pair.first] = ComparisonCell(
                0.0 - pair.mean_difference, p_value
            )
        return [
            (RunLabel(row), [cells.get((row, column)) for column in methods])
            for row in methods
        ]

    @property
    def findings(self) -> Findings | None:
        """The facts behind the key findings, `None` without Variants."""
        rows = self.variants
        baseline = self.local_bm25_mean(NDCG)
        quality = _lead([(row.mean, row.label) for row in rows], max)
        if quality is None or baseline is None:
            return None
        api_methods = {
            name for name, variant in VARIANTS.items() if not variant.torch_device
        }
        tested = [
            pair for pair in self.bm25_comparisons if pair.adjusted_p_value is not None
        ]
        reranker_pairs = self.reranker_comparisons
        rerankers_tested = bool(reranker_pairs) and all(
            pair.adjusted_p_value is not None for pair in reranker_pairs
        )
        return Findings(
            variant_count=len(rows),
            baseline=baseline,
            quality=quality,
            latency=_lead([(row.p50, row.label) for row in rows], min),
            api_cost=_lead(
                [
                    (row.cost_per_1000, row.label)
                    for row in rows
                    if row.label.method in api_methods
                ],
                min,
            ),
            significant_improvements=(
                self.significant_improvements if len(tested) == len(rows) else None
            ),
            significant_reranker_differences=(
                self.significant_reranker_differences if rerankers_tested else None
            ),
            reranker_comparisons=len(reranker_pairs),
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
