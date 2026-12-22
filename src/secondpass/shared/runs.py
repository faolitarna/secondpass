"""Runs: the ranked Candidates of each Query, and their TREC run files."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from secondpass.shared.files import InvalidDataError, replace_file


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


def rank_keeping_order(candidates: Sequence[ScoredCandidate]) -> list[ScoredCandidate]:
    """Sort by score, best first. Of equal scores, the input order stays.

    The input is in First stage order. ir_measures sorts a Run again by score and
    then by document ID, and it ignores the order of the lines. So the order alone
    cannot keep ties in First stage order: the scores must differ. A score that is
    not below the score before it becomes the next float below that score. A score
    that is already below it does not change, so no distinct scores swap places.
    """
    ordered = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    result: list[ScoredCandidate] = []
    for candidate in ordered:
        score = candidate.score
        if result and score >= result[-1].score:
            score = math.nextafter(result[-1].score, -math.inf)
        result.append(ScoredCandidate(candidate.doc_id, score))
    return result


def top_candidates(
    scored_documents: Iterable[tuple[str, str, float]],
    query_ids: Sequence[str],
    candidate_count: int,
) -> Run:
    """Keep the best k scored documents of each Query in `query_ids`."""
    wanted = set(query_ids)
    candidates_by_query: dict[str, list[ScoredCandidate]] = {}
    for query_id, doc_id, score in scored_documents:
        if query_id in wanted:
            candidate = ScoredCandidate(doc_id, score)
            candidates_by_query.setdefault(query_id, []).append(candidate)
    return {
        query_id: rank(candidates)[:candidate_count]
        for query_id, candidates in candidates_by_query.items()
    }


def write_run(path: Path, run: Run, tag: str) -> None:
    """Write a Run as `query_id Q0 doc_id rank score tag`, one line per Candidate."""
    lines = [
        f"{query_id} Q0 {candidate.doc_id} {position} {candidate.score} {tag}"
        for query_id, candidates in run.items()
        for position, candidate in enumerate(candidates, start=1)
    ]
    replace_file(path, "\n".join(lines) + "\n")


class RunFileError(InvalidDataError):
    """A run file does not have the TREC run format."""


def read_run(path: Path) -> Run:
    """Read a run file. The order of the lines is the order of the Candidates."""
    try:
        lines = path.read_text().splitlines()
    except UnicodeDecodeError as err:
        raise RunFileError(f"{path}: {err}") from err
    run: Run = {}
    for line_number, line in enumerate(lines, start=1):
        fields = line.split()
        if len(fields) != 6:
            raise RunFileError(
                f"{path}:{line_number}: expected 6 fields, got {len(fields)}"
            )
        query_id, _, doc_id, _, score_text, _ = fields
        try:
            score = float(score_text)
        except ValueError as err:
            raise RunFileError(
                f"{path}:{line_number}: the score {score_text!r} is not a number"
            ) from err
        run.setdefault(query_id, []).append(ScoredCandidate(doc_id, score))
    return run
