"""The Variant seam: it runs any Variant over the Candidates of the First stage.

An adapter only scores. The seam times each attempt, writes the Call log, resumes
from it, and retries the attempts that can succeed on a second try.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from secondpass.call_log import (
    OK,
    Attempt,
    Usage,
    append_attempt,
    read_call_log,
    scores_by_query,
)
from secondpass.runs import Run, ScoredCandidate, rank_keeping_order

# Settled in AGENTS.md: the seam retries a failed Call up to 3 times.
MAX_RETRIES = 3
# The wait before each retry when the response gives no Retry-After.
BACKOFF_SECONDS = (1.0, 2.0, 4.0)


@dataclass(frozen=True)
class Scores:
    """The new score of each document, in the order given, and the usage."""

    scores: Sequence[float]
    usage: Usage


class CallFailedError(Exception):
    """A Call to a Reranker failed.

    `status` is the HTTP status, `timeout`, or the name of a check that the answer
    failed. `retryable` is true when a second try can succeed. `retry_after` is the
    wait in seconds that the response asks for. `usage` is the usage of an answer
    that came back but failed a check, because that answer can be billed.
    """

    def __init__(
        self,
        status: str,
        message: str,
        retryable: bool = False,
        retry_after: float | None = None,
        usage: Usage | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.usage = usage


class VariantAdapter(Protocol):
    """The adapter of one Variant: it scores the documents of one Query."""

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        """Score the documents for the Query, in the order given.

        `doc_ids[i]` is the Document ID of `document_texts[i]`, in First stage order.

        Raise `CallFailedError` when the Call fails.
        """
        ...


@dataclass(frozen=True)
class _Timing:
    clock: Callable[[], float]
    wait: Callable[[float], None]


@dataclass(frozen=True)
class _QueryCall:
    """What the Call for one Query needs: the Query and its Candidates."""

    query_id: str
    query: str
    doc_ids: Sequence[str]
    texts: Sequence[str]


def _attempt_once(
    variant: VariantAdapter,
    call: _QueryCall,
    call_log: Path,
    clock: Callable[[], float],
) -> dict[str, float]:
    """Make one attempt, log it, and return the scores.

    Raise `CallFailedError` when the attempt fails.
    """
    start = clock()
    try:
        result = variant.score(call.query, call.doc_ids, call.texts)
    except CallFailedError as err:
        usage = err.usage or Usage(cost=None)
        failed = Attempt(call.query_id, clock() - start, err.status, usage, None)
        append_attempt(call_log, failed)
        raise
    scores = dict(zip(call.doc_ids, map(float, result.scores), strict=True))
    append_attempt(
        call_log, Attempt(call.query_id, clock() - start, OK, result.usage, scores)
    )
    return scores


def _seconds_to_wait(err: CallFailedError, retry: int) -> float:
    """The wait that the response asks for, or else the backoff of this retry."""
    return BACKOFF_SECONDS[retry] if err.retry_after is None else err.retry_after


def _call_with_retries(
    variant: VariantAdapter, call: _QueryCall, call_log: Path, timing: _Timing
) -> dict[str, float]:
    """Make the Call for one Query, retry it if it can succeed, return the scores."""
    for retry in range(MAX_RETRIES):
        try:
            return _attempt_once(variant, call, call_log, timing.clock)
        except CallFailedError as err:
            if not err.retryable:
                raise
            timing.wait(_seconds_to_wait(err, retry))
    return _attempt_once(variant, call, call_log, timing.clock)


def rerank(
    first_stage: Run,
    queries: Mapping[str, str],
    document_texts: Mapping[str, str],
    load_variant: Callable[[], VariantAdapter],
    call_log: Path,
    after_query: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
    wait: Callable[[float], None] = time.sleep,
) -> Run:
    """Score the Candidates of each Query and sort them by the new score.

    Tied scores keep the First stage order. The scores in the Run change by the
    smallest step to make that so (see `rank_keeping_order`). The Call log keeps
    the raw scores.

    A Query with a successful attempt in the Call log is not called again. The
    Variant is loaded only when a Query is left to call.
    """
    timing = _Timing(clock, wait)
    done = scores_by_query(read_call_log(call_log))
    variant: VariantAdapter | None = None
    run: Run = {}
    for query_id, candidates in first_stage.items():
        doc_ids = [candidate.doc_id for candidate in candidates]
        scores = done.get(query_id)
        if scores is None:
            if variant is None:
                variant = load_variant()
            texts = [document_texts[doc_id] for doc_id in doc_ids]
            call = _QueryCall(query_id, queries[query_id], doc_ids, texts)
            scores = _call_with_retries(variant, call, call_log, timing)
        run[query_id] = rank_keeping_order(
            [ScoredCandidate(doc_id, scores[doc_id]) for doc_id in doc_ids]
        )
        after_query()
    return run
