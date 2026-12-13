"""Runs: the ranked Candidates of each Query, and their TREC run files."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScoredCandidate:
    """One Candidate of a Run with the score that ranked it."""

    doc_id: str
    score: float


# Query ID to its Candidates, best first.
type Run = dict[str, list[ScoredCandidate]]


def rank(candidates: Iterable[ScoredCandidate]) -> list[ScoredCandidate]:
    """Sort by score, best first. Of equal scores, the higher document ID is first.

    trec_eval scores a Run in this order and ignores the order of the run file.
    """
    return sorted(candidates, key=lambda c: (c.score, c.doc_id), reverse=True)


def top_candidates(
    scored_docs: Iterable[tuple[str, str, float]], query_ids: Sequence[str], k: int
) -> Run:
    """Keep the best k scored documents of each Query in `query_ids`."""
    wanted = set(query_ids)
    by_query: dict[str, list[ScoredCandidate]] = {}
    for query_id, doc_id, score in scored_docs:
        if query_id in wanted:
            by_query.setdefault(query_id, []).append(ScoredCandidate(doc_id, score))
    return {query_id: rank(found)[:k] for query_id, found in by_query.items()}


def write_run(path: Path, run: Run, tag: str) -> None:
    """Write a Run as `query_id Q0 doc_id rank score tag`, one line per Candidate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{query_id} Q0 {c.doc_id} {position} {c.score} {tag}"
        for query_id, candidates in run.items()
        for position, c in enumerate(candidates, start=1)
    ]
    path.write_text("\n".join(lines) + "\n")


class RunFileError(ValueError):
    """A run file line does not have the six fields of the TREC run format."""


def read_run(path: Path) -> Run:
    """Read a run file. The order of the lines is the order of the Candidates."""
    run: Run = {}
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        fields = line.split()
        if len(fields) != 6:
            raise RunFileError(f"{path}:{number}: expected 6 fields, got {len(fields)}")
        query_id, _, doc_id, _, score, _ = fields
        run.setdefault(query_id, []).append(ScoredCandidate(doc_id, float(score)))
    return run
