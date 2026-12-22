"""The Evaluation: the score of each Run on each Query for each Metric."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any, Self

from secondpass.first_stage.retrieve import FIRST_STAGE_RUN_NAMES
from secondpass.shared.files import InvalidDataError, replace_file
from secondpass.shared.runs import Run, rank

if TYPE_CHECKING:
    from ir_measures import Qrel, ScoredDoc

# Metric names shared by the scores and tables.
CUTOFF = 10
NDCG = f"nDCG@{CUTOFF}"
JUDGED = f"Judged@{CUTOFF}"
RECALL = "Recall@100"
ORACLE = f"Oracle {NDCG}"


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
    """The Variant and the Run number of a scored Variant Run."""

    variant: str
    run_number: int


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
    # Only live evaluations need the source Grades to explain rank movements.
    grades: Mapping[tuple[str, str], int] = field(
        default_factory=dict, compare=False, repr=False
    )

    @property
    def run_names(self) -> list[str]:
        """The Run names, in the order they were evaluated."""
        return list(dict.fromkeys(score.run for score in self._scores))

    @property
    def metrics(self) -> list[str]:
        """The Metrics shared by all Runs, in evaluation order."""
        return list(
            dict.fromkeys(
                score.metric
                for score in self._scores
                if score.metric not in (RECALL, ORACLE)
            )
        )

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
            name: RunDetails(run["variant"], run["run_number"])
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
    return {NDCG: ir_measures.nDCG @ CUTOFF, JUDGED: ir_measures.Judged @ CUTOFF}


def _check_candidates(run_name: str, run: Run, query_ids: Sequence[str]) -> None:
    # ir_measures skips a Query without Candidates, which would raise the mean.
    missing = sorted(set(query_ids) - run.keys())
    if missing:
        raise MissingQueryError(f"Run {run_name} has no Candidates for {missing}")


def _scored_documents(run: Run, query_ids: Sequence[str]) -> list[ScoredDoc]:
    """The Candidates of the Queries, with a score that keeps their exact order."""
    import ir_measures

    wanted = set(query_ids)
    # The scorer rounds close scores to ties. Distinct positions preserve
    # the order that rank_keeping_order encoded in adjacent floats.
    return [
        ir_measures.ScoredDoc(query_id, candidate.doc_id, -position)
        for query_id, candidates in run.items()
        if query_id in wanted
        for position, candidate in enumerate(rank(candidates), 1)
    ]


def _in_grade_order(
    documents: Iterable[ScoredDoc], grades: Mapping[tuple[str, str], int]
) -> list[ScoredDoc]:
    """The same Candidates in the best possible order: by their Grade."""
    import ir_measures

    return [
        ir_measures.ScoredDoc(
            doc.query_id, doc.doc_id, grades.get((doc.query_id, doc.doc_id), 0)
        )
        for doc in documents
    ]


def _score_queries(
    metrics: Mapping[str, Any], qrels: list[Qrel], documents: list[ScoredDoc]
) -> dict[str, dict[str, float]]:
    """The score of each Query, by Metric name in the order of `metrics`."""
    import ir_measures

    names = {measure: name for name, measure in metrics.items()}
    scores: dict[str, dict[str, float]] = {name: {} for name in metrics}
    for result in ir_measures.iter_calc(list(names), qrels, documents):
        scores[names[result.measure]][result.query_id] = float(result.value)
    return scores


def _score_first_stage(
    qrels: list[Qrel],
    documents: list[ScoredDoc],
    grades: Mapping[tuple[str, str], int],
) -> dict[str, dict[str, float]]:
    """The Metrics that only a First stage Run has: its recall and its Oracle."""
    import ir_measures

    recall = _score_queries({RECALL: ir_measures.R(rel=2) @ 100}, qrels, documents)
    # Score the same Candidates in Grade order against the full Qrels.
    oracle = _score_queries(
        {ORACLE: _metrics()[NDCG]}, qrels, _in_grade_order(documents, grades)
    )
    return recall | oracle


def _complete_scores(
    run_name: str,
    metric: str,
    score_by_query: Mapping[str, float],
    query_ids: Sequence[str],
) -> list[_Score]:
    """One score for each Query. Raise `MissingQueryError` if a Query has none."""
    # A Query without Grades gets no score, which would also raise the mean.
    unscored = [query_id for query_id in query_ids if query_id not in score_by_query]
    if unscored:
        raise MissingQueryError(f"Run {run_name} has no {metric} for {unscored}")
    return [
        _Score(run_name, query_id, metric, score_by_query[query_id])
        for query_id in query_ids
    ]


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

    wanted = set(query_ids)
    subset_qrels = [
        ir_measures.Qrel(query_id, doc_id, grade)
        for query_id, doc_id, grade in qrels
        if query_id in wanted
    ]
    grades = {(q.query_id, q.doc_id): q.relevance for q in subset_qrels}
    scores: list[_Score] = []
    for run_name, run in runs.items():
        _check_candidates(run_name, run, query_ids)
        documents = _scored_documents(run, query_ids)
        scores_by_metric = _score_queries(_metrics(), subset_qrels, documents)
        if run_name in FIRST_STAGE_RUN_NAMES:
            scores_by_metric |= _score_first_stage(subset_qrels, documents, grades)
        for metric, score_by_query in scores_by_metric.items():
            scores += _complete_scores(run_name, metric, score_by_query, query_ids)
    return Evaluation(
        subset, tuple(query_ids), tuple(scores), dict(run_details or {}), grades
    )
