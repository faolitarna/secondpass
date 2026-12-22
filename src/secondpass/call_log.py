"""The Call log: one line for each attempt of each Call of one Variant Run.

The `rerank` command appends a line after each attempt, so a stopped command
resumes from the Queries that are already in the log. Each line holds the start
of its attempt in UTC.
"""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from secondpass.shared.files import InvalidDataError, check_duration

OK = "ok"


@dataclass(frozen=True)
class Usage:
    """What one Call used. `cost` is in USD, and is `None` when it is unknown."""

    cost: float | None
    search_units: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None


@dataclass(frozen=True)
class Attempt:
    """One attempt of the Call for one Query.

    `status` is `ok`, an HTTP status such as `429`, or `timeout`. `scores` maps each
    Candidate to its new score, and is `None` when the attempt failed. `started_at` is
    the UTC start of the attempt as an ISO 8601 string, and is `None` for a line
    written before the field existed.
    """

    query_id: str
    seconds: float
    status: str
    usage: Usage
    scores: dict[str, float] | None
    started_at: str | None


def append_attempt(path: Path, attempt: Attempt) -> None:
    """Add one line to the end of the Call log.

    The fields of the usage sit on the line itself, next to the other fields.
    """
    line = asdict(attempt)
    line.update(line.pop("usage"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        log.write(json.dumps(line) + "\n")


def _check_start_time(value: object) -> None:
    if value is None:
        return
    message = "started_at must be an ISO 8601 timestamp with a UTC offset or null."
    if not isinstance(value, str):
        raise ValueError(message)
    try:
        start = datetime.fromisoformat(value)
    except ValueError as err:
        raise ValueError(message) from err
    if start.tzinfo is None:
        raise ValueError(message)


def _attempt(line: str) -> Attempt:
    fields = json.loads(line)
    if not isinstance(fields, dict):
        raise ValueError("Expected a JSON object.")
    check_duration("seconds", fields.get("seconds"))
    _check_start_time(fields.get("started_at"))
    usage = Usage(
        fields.pop("cost"),
        fields.pop("search_units"),
        fields.pop("total_tokens"),
        # Call logs written before `cached_tokens` existed lack it: read it as unknown.
        fields.pop("cached_tokens", None),
    )
    # Call logs written before `started_at` existed lack it: read it as unknown.
    started_at = fields.pop("started_at", None)
    return Attempt(usage=usage, started_at=started_at, **fields)


def read_call_log(path: Path) -> list[Attempt]:
    """Every attempt in the Call log, in the order they were made."""
    if not path.exists():
        return []
    attempts = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line:
            continue
        try:
            attempts.append(_attempt(line))
        except (ValueError, KeyError, TypeError, OverflowError) as err:
            raise InvalidDataError(f"{path}, line {number}: {err}") from err
    return attempts


def scores_by_query(attempts: list[Attempt]) -> dict[str, dict[str, float]]:
    """The scores of each Query that has a successful attempt."""
    return {
        attempt.query_id: attempt.scores
        for attempt in attempts
        if attempt.status == OK and attempt.scores is not None
    }


def format_cost(cost: float | None) -> str:
    """A cost in USD as the report and the command line show it."""
    return "unknown" if cost is None else f"${cost:.4f}"


def run_cost(attempts: list[Attempt]) -> float | None:
    """The cost of a Run: the sum over its attempts. `None` if a cost is unknown.

    With no attempts, nothing was logged, so the cost is unknown. A failed attempt
    with no cost is not billed (inference), so only a successful attempt without a
    cost makes the sum unknown.
    """
    if not attempts:
        return None
    total = 0.0
    for attempt in attempts:
        cost = attempt.usage.cost
        if cost is None:
            if attempt.status == OK:
                return None
            continue
        total += cost
    return total
