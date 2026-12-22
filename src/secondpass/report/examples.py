"""Exploratory examples across individual Variant Runs."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import log2

from secondpass.first_stage.retrieve import LOCAL_RUN_NAME
from secondpass.report.evaluate import CUTOFF, NDCG, ORACLE, Evaluation
from secondpass.shared.runs import Run, rank

IMPROVEMENT = "Largest improvement"
REGRESSION = "Largest regression"
HEADROOM = "Most remaining headroom"
TITLES = (IMPROVEMENT, REGRESSION, HEADROOM)


@dataclass(frozen=True)
class Document:
    doc_id: str
    grade: int | None
    baseline_rank: int
    run_rank: int


@dataclass(frozen=True)
class Example:
    query_id: str
    run_name: str
    baseline: float
    score: float
    oracle: float
    documents: tuple[Document, ...] = ()

    @property
    def improvement(self) -> float:
        return self.score - self.baseline


def select_examples(
    evaluation: Evaluation,
    runs: Mapping[str, Run],
    grades: Mapping[tuple[str, str], int],
) -> tuple[Example | None, ...]:
    """Break equal differences by Query ID, Variant and numeric Run number."""
    if not evaluation.run_details or LOCAL_RUN_NAME not in runs:
        return (None,) * len(TITLES)
    baseline = evaluation.per_query(LOCAL_RUN_NAME, NDCG)
    oracle = evaluation.per_query(LOCAL_RUN_NAME, ORACLE)
    best: dict[str, Example] = {}
    maxima = dict.fromkeys(TITLES, 0.0)
    details = evaluation.run_details
    names = sorted(details, key=lambda n: (details[n].variant, details[n].run_number))
    scores = {name: evaluation.per_query(name, NDCG) for name in names}
    for query in sorted(evaluation.query_ids):
        for name in names:
            score = scores[name][query]
            delta = score - baseline[query]
            for category, value in (
                (IMPROVEMENT, delta),
                (REGRESSION, -delta),
                (HEADROOM, oracle[query] - score),
            ):
                if value > maxima[category]:
                    maxima[category] = value
                    best[category] = Example(
                        query, name, baseline[query], score, oracle[query]
                    )
    return tuple(
        replace(example, documents=_documents(example, title, runs, grades))
        if (example := best.get(title))
        else None
        for title in TITLES
    )


def _discount(rank: int) -> float:
    return 1 / log2(rank + 1) if rank <= CUTOFF else 0.0


def _documents(
    example: Example,
    title: str,
    runs: Mapping[str, Run],
    grades: Mapping[tuple[str, str], int],
) -> tuple[Document, ...]:
    """The ideal DCG is constant within a Query, so DCG orders contributions."""
    query = example.query_id
    baseline = {
        doc.doc_id: rank
        for rank, doc in enumerate(rank(runs[LOCAL_RUN_NAME][query]), 1)
    }
    ranked = [
        Document(
            doc.doc_id, grades.get((query, doc.doc_id)), baseline[doc.doc_id], rank
        )
        for rank, doc in enumerate(rank(runs[example.run_name][query]), 1)
    ]
    # Keep the Run order among equal Grades so ties cause no extra movement.
    ideal = sorted(ranked, key=lambda doc: doc.grade or 0, reverse=True)
    contributions = []
    for oracle_rank, doc in enumerate(ideal, 1):
        before, after = doc.baseline_rank, doc.run_rank
        if title == REGRESSION:
            before, after = after, before
        elif title == HEADROOM:
            before, after = doc.run_rank, oracle_rank
        change = (doc.grade or 0) * (_discount(after) - _discount(before))
        if change > 0:
            contributions.append((change, doc))
    contributions.sort(key=lambda pair: (-pair[0], pair[1].doc_id))
    return tuple(doc for _, doc in contributions[:3])
