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
    return sorted(
        candidates,
        key=lambda candidate: (candidate.score, candidate.doc_id),
        reverse=True,
    )


def top_candidates(
    scored_docs: Iterable[tuple[str, str, float]],
    query_ids: Sequence[str],
    candidate_count: int,
) -> Run:
    """Keep the best k scored documents of each Query in `query_ids`."""
    wanted = set(query_ids)
    candidates_by_query: dict[str, list[ScoredCandidate]] = {}
    for query_id, doc_id, score in scored_docs:
        if query_id in wanted:
            candidate = ScoredCandidate(doc_id, score)
            candidates_by_query.setdefault(query_id, []).append(candidate)
    return {
        query_id: rank(candidates)[:candidate_count]
        for query_id, candidates in candidates_by_query.items()
    }


def write_run(path: Path, run: Run, tag: str) -> None:
    """Write a Run as `query_id Q0 doc_id rank score tag`, one line per Candidate.

    The lines go to a temporary file, which then takes the place of `path`. A
    program that stops halfway so leaves no half-written run file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{query_id} Q0 {candidate.doc_id} {position} {candidate.score} {tag}"
        for query_id, candidates in run.items()
        for position, candidate in enumerate(candidates, start=1)
    ]
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text("\n".join(lines) + "\n")
    temporary_path.replace(path)


class RunFileError(ValueError):
    """A run file line does not have the six fields of the TREC run format."""


def read_run(path: Path) -> Run:
    """Read a run file. The order of the lines is the order of the Candidates."""
    run: Run = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        fields = line.split()
        if len(fields) != 6:
            raise RunFileError(
                f"{path}:{line_number}: expected 6 fields, got {len(fields)}"
            )
        query_id, _, doc_id, _, score, _ = fields
        run.setdefault(query_id, []).append(ScoredCandidate(doc_id, float(score)))
    return run
