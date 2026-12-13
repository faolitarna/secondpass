"""The Variant seam: it runs any Variant over the Candidates of the First stage.

An adapter only scores. The seam times each attempt, writes the Call log, resumes
from it, and retries the attempts that can succeed on a second try.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from secondpass.call_log import OK, Attempt, append_attempt, read_call_log
from secondpass.call_log import scores_by_query as logged_scores
from secondpass.runs import Run, ScoredCandidate, rank

# Settled in AGENTS.md: the seam retries a failed Call up to 3 times.
MAX_RETRIES = 3
# The wait before each retry when the response gives no Retry-After.
BACKOFF_SECONDS = (1.0, 2.0, 4.0)


@dataclass(frozen=True)
class Usage:
    """What one Call used. `cost` is in USD, and is `None` when it is unknown."""

    cost: float | None
    search_units: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class Scores:
    """The new score of each document, in the order given, and the usage."""

    scores: Sequence[float]
    usage: Usage


class CallFailedError(Exception):
    """A Call to a Reranker failed.

    `status` is the HTTP status or `timeout`. `retryable` is true when a second try
    can succeed. `retry_after` is the wait in seconds that the response asks for.
    """

    def __init__(
        self, status: str, message: str, retryable: bool, retry_after: float | None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


class VariantAdapter(Protocol):
    """The adapter of one Variant: it scores the documents of one Query."""

    def score(self, query: str, document_texts: Sequence[str]) -> Scores:
        """Score the documents for the Query, in the order given.

        Raise `CallFailedError` when the Call fails.
        """
        ...


@dataclass(frozen=True)
class _Timing:
    clock: Callable[[], float]
    wait: Callable[[float], None]


def _call_with_retries(
    variant: VariantAdapter,
    query_id: str,
    query: str,
    doc_ids: Sequence[str],
    texts: Sequence[str],
    call_log: Path,
    timing: _Timing,
) -> dict[str, float]:
    """Make the Call for one Query, log each attempt, and return the scores."""
    for retry in range(MAX_RETRIES + 1):
        start = timing.clock()
        try:
            result = variant.score(query, texts)
        except CallFailedError as err:
            seconds = timing.clock() - start
            append_attempt(
                call_log,
                Attempt(query_id, seconds, err.status, None, None, None, None),
            )
            if not err.retryable or retry == MAX_RETRIES:
                raise
            wait = err.retry_after
            timing.wait(BACKOFF_SECONDS[retry] if wait is None else wait)
            continue
        seconds = timing.clock() - start
        scores = dict(zip(doc_ids, map(float, result.scores), strict=True))
        usage = result.usage
        append_attempt(
            call_log,
            Attempt(
                query_id,
                seconds,
                OK,
                usage.cost,
                usage.search_units,
                usage.total_tokens,
                scores,
            ),
        )
        return scores
    raise AssertionError("unreachable")  # pragma: no cover


def rerank(
    first_stage: Run,
    queries: Mapping[str, str],
    document_texts: Mapping[str, str],
    variant: VariantAdapter,
    call_log: Path,
    after_query: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
    wait: Callable[[float], None] = time.sleep,
) -> Run:
    """Score the Candidates of each Query and sort them by the new score.

    A Query with a successful attempt in the Call log is not called again.
    """
    timing = _Timing(clock, wait)
    done = logged_scores(read_call_log(call_log))
    run: Run = {}
    for query_id, candidates in first_stage.items():
        doc_ids = [candidate.doc_id for candidate in candidates]
        scores = done.get(query_id)
        if scores is None:
            texts = [document_texts[doc_id] for doc_id in doc_ids]
            scores = _call_with_retries(
                variant, query_id, queries[query_id], doc_ids, texts, call_log, timing
            )
        run[query_id] = rank(
            ScoredCandidate(doc_id, scores[doc_id]) for doc_id in doc_ids
        )
        after_query()
    return run
