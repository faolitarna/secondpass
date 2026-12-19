"""The Evaluation: the score of each Run on each Query for each Metric."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Self

from secondpass.files import InvalidDataError, replace_file
from secondpass.runs import Run

# The name of the Metric that the scores and the tables use.
NDCG = "nDCG@10"


class MissingQueryError(ValueError):
    """A Query of the subset has no Candidates in a Run, or no score."""


@dataclass(frozen=True)
class _Score:
    run: str
    query_id: str
    metric: str
    value: float


@dataclass(frozen=True)
class RunDetails:
    """The Variant and pass number of a scored Variant Run."""

    variant: str
    pass_number: int | None


@dataclass(frozen=True)
class Evaluation:
    """The scores of some Runs on the Queries of one subset.

    Only the score of each Query is kept. Each mean is computed from them when
    it is asked for, so a mean cannot disagree with its scores.
    """

    subset: str
    query_ids: tuple[str, ...]
    _scores: tuple[_Score, ...]
    run_details: Mapping[str, RunDetails] = field(default_factory=dict)

    @property
    def run_names(self) -> list[str]:
        """The Run names, in the order they were evaluated."""
        return list(dict.fromkeys(score.run for score in self._scores))

    @property
    def metrics(self) -> list[str]:
        """The Metric names, in the order of `_metrics()`."""
        return list(dict.fromkeys(score.metric for score in self._scores))

    def per_query(self, run_name: str, metric: str) -> dict[str, float]:
        """The score of each Query, in the order of `query_ids`."""
        found = {
            score.query_id: score.value
            for score in self._scores
            if score.run == run_name and score.metric == metric
        }
        if not found:
            raise KeyError(f"No {metric} scores for the Run {run_name}.")
        return {query_id: found[query_id] for query_id in self.query_ids}

    def mean(self, run_name: str, metric: str) -> float:
        """The mean of one Metric over all the Queries, for one Run."""
        return fmean(self.per_query(run_name, metric).values())

    def save(self, path: Path) -> None:
        """Write one score array per Run and Metric, in Query order."""
        grouped: dict[str, dict[str, dict[str, float]]] = {}
        for score in self._scores:
            grouped.setdefault(score.run, {}).setdefault(score.metric, {})[
                score.query_id
            ] = score.value
        runs = {}
        for name, metrics in grouped.items():
            details = self.run_details.get(name)
            runs[name] = {
                **(vars(details) if details else {}),
                "scores": {
                    metric: [values[query_id] for query_id in self.query_ids]
                    for metric, values in metrics.items()
                },
            }
        data = {"subset": self.subset, "query_ids": self.query_ids, "runs": runs}
        replace_file(path, json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a grouped export or an earlier export with one record per score."""
        data = json.loads(path.read_text())
        query_ids = tuple(data["query_ids"])
        runs = data.get("runs", {})
        details = {
            name: RunDetails(run["variant"], run["pass_number"])
            for name, run in runs.items()
            if "variant" in run
        }
        if "scores" in data:
            scores = tuple(_Score(**score) for score in data["scores"])
        else:
            scores = tuple(_load_grouped_scores(path, query_ids, runs))
        return cls(data["subset"], query_ids, scores, details)


def _load_grouped_scores(
    path: Path, query_ids: tuple[str, ...], runs: Mapping[str, Any]
) -> Iterable[_Score]:
    for name, run in runs.items():
        for metric, values in run["scores"].items():
            if not isinstance(values, list) or len(values) != len(query_ids):
                raise InvalidDataError(
                    f"{path}: Run {name} needs one {metric} score per Query."
                )
            for query_id, value in zip(query_ids, values, strict=True):
                yield _Score(name, query_id, metric, value)


def _metrics() -> dict[str, Any]:
    """Each Metric by name, as an ir_measures object. Add new Metrics here."""
    import ir_measures

    # See docs/reranker-comparison-design-and-predictions.md,
    # section "Metrics": nDCG@10 with the Grade (0 to 3) as the gain.
    # Built directly: parse_measure uses ast.Num, which Python 3.14 removes.
    return {NDCG: ir_measures.nDCG @ 10}


def evaluate(
    runs: Mapping[str, Run],
    qrels: Iterable[tuple[str, str, int]],
    subset: str,
    query_ids: Sequence[str],
    *,
    run_details: Mapping[str, RunDetails] | None = None,
) -> Evaluation:
    """Score each Run on each Query of the subset, for every Metric."""
    import ir_measures

    metrics = _metrics()
    names = {measure: name for name, measure in metrics.items()}
    wanted = set(query_ids)
    subset_qrels = [
        ir_measures.Qrel(query_id, doc_id, grade)
        for query_id, doc_id, grade in qrels
        if query_id in wanted
    ]
    scores: list[_Score] = []
    for run_name, run in runs.items():
        # ir_measures skips a Query without Candidates, which would raise the mean.
        missing = sorted(wanted - run.keys())
        if missing:
            raise MissingQueryError(f"Run {run_name} has no Candidates for {missing}")
        scored_documents = [
            ir_measures.ScoredDoc(query_id, candidate.doc_id, candidate.score)
            for query_id, candidates in run.items()
            if query_id in wanted
            for candidate in candidates
        ]
        values = {
            (result.query_id, names[result.measure]): float(result.value)
            for result in ir_measures.iter_calc(
                list(names), subset_qrels, scored_documents
            )
        }
        for metric in metrics:
            # A Query without Grades gets no score, which would also raise the mean.
            unscored = [
                query_id for query_id in query_ids if (query_id, metric) not in values
            ]
            if unscored:
                raise MissingQueryError(
                    f"Run {run_name} has no {metric} for {unscored}"
                )
            scores += [
                _Score(run_name, query_id, metric, values[query_id, metric])
                for query_id in query_ids
            ]
    return Evaluation(subset, tuple(query_ids), tuple(scores), dict(run_details or {}))
