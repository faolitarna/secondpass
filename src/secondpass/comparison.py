"""Measure variation across Runs and compare methods on paired Queries."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from statistics import fmean


@dataclass(frozen=True)
class Quality:
    """The nDCG@10 scores of each completed Run, in the same Query order."""

    runs: tuple[tuple[float, ...], ...]

    @property
    def per_query(self) -> tuple[float, ...]:
        """One score per Query, averaged over this method's completed Runs."""
        return tuple(fmean(scores) for scores in zip(*self.runs, strict=True))

    @property
    def run_range(self) -> tuple[float, float] | None:
        """The observed range of overall Run means, if two Runs finished."""
        if len(self.runs) < 2:
            return None
        means = [fmean(run) for run in self.runs]
        return min(means), max(means)

    @property
    def query_change(self) -> float | None:
        """Mean absolute score difference over Queries and pairs of Runs."""
        if len(self.runs) < 2:
            return None
        return fmean(
            abs(left - right)
            for first, second in combinations(self.runs, 2)
            for left, right in zip(first, second, strict=True)
        )


@dataclass(frozen=True)
class Comparison:
    """Quality difference and Query counts for the first method versus the second."""

    first: str
    second: str
    mean_difference: float
    wins: int
    ties: int
    losses: int
    p_value: float | None


def _paired_p_value(differences: Sequence[float]) -> float | None:
    if len(differences) < 2:
        return None
    if len(set(differences)) == 1:
        # The t statistic has a zero denominator. Use the limiting p-value.
        return 1.0 if differences[0] == 0.0 else 0.0

    from scipy.stats import ttest_1samp

    # A paired t-test is a one-sample t-test of the paired differences.
    return float(ttest_1samp(differences, 0).pvalue)


def _paired_comparisons(
    methods: Sequence[tuple[str, tuple[float, ...]]],
) -> Iterator[Comparison]:
    for (first, left), (second, right) in combinations(methods, 2):
        differences = [a - b for a, b in zip(left, right, strict=True)]
        yield Comparison(
            first=first,
            second=second,
            mean_difference=fmean(differences),
            wins=sum(delta > 0 for delta in differences),
            ties=differences.count(0.0),
            losses=sum(delta < 0 for delta in differences),
            p_value=_paired_p_value(differences),
        )


def compare(methods: Sequence[tuple[str, Quality]]) -> list[Comparison]:
    """Compare all available method pairs with a Holm correction across the tests."""
    rows = list(
        _paired_comparisons([(name, quality.per_query) for name, quality in methods])
    )
    tests = [
        (index, row.p_value)
        for index, row in enumerate(rows)
        if row.p_value is not None
    ]
    if len(tests) != 6:
        return [replace(row, p_value=None) for row in rows]

    from statsmodels.stats.multitest import multipletests

    adjusted = multipletests([p for _, p in tests], method="holm")[1]
    for (index, _), p_value in zip(tests, adjusted, strict=True):
        rows[index] = replace(rows[index], p_value=float(p_value))
    return rows
