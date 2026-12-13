"""The Call log: one line for each attempt of each Call of one Variant Run.

The `rerank` command appends a line after each attempt, so a stopped command
resumes from the Queries that are already in the log.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

OK = "ok"


@dataclass(frozen=True)
class Attempt:
    """One attempt of the Call for one Query.

    `status` is `ok`, an HTTP status such as `429`, or `timeout`. `scores` maps each
    Candidate to its new score, and is `None` when the attempt failed. `cost` is in
    USD, and is `None` when the response did not give it.
    """

    query_id: str
    seconds: float
    status: str
    cost: float | None
    search_units: int | None
    total_tokens: int | None
    scores: dict[str, float] | None


def append_attempt(path: Path, attempt: Attempt) -> None:
    """Add one line to the end of the Call log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        log.write(json.dumps(asdict(attempt)) + "\n")


def read_call_log(path: Path) -> list[Attempt]:
    """Every attempt in the Call log, in the order they were made."""
    if not path.exists():
        return []
    return [
        Attempt(**json.loads(line)) for line in path.read_text().splitlines() if line
    ]


def scores_by_query(attempts: list[Attempt]) -> dict[str, dict[str, float]]:
    """The scores of each Query that has a successful attempt."""
    return {
        attempt.query_id: attempt.scores
        for attempt in attempts
        if attempt.status == OK and attempt.scores is not None
    }


def run_cost(attempts: list[Attempt]) -> float | None:
    """The cost of a Run: the sum over its attempts. `None` if a cost is unknown.

    A failed attempt with no cost is not billed (inference), so only a successful
    attempt without a cost makes the sum unknown.
    """
    total = 0.0
    for attempt in attempts:
        if attempt.cost is None:
            if attempt.status == OK:
                return None
            continue
        total += attempt.cost
    return total
