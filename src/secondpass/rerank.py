"""The Variant seam: it runs any Variant over the Candidates of the First stage.

An adapter only scores. The seam times each attempt, writes the Call log (with the
UTC start of each attempt), resumes from it, and retries the attempts that can
succeed on a second try.

`variant_run_is_current` checks the files of a Variant Run before any slow work.
`make_variant_run` makes the Run together with its record and the measurements
of its Variant (the load time and the hardware), and writes the run file last.
`check_variant_run` checks an existing Run.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from secondpass import paths, variant_measurements
from secondpass.call_log import (
    OK,
    Attempt,
    Usage,
    append_attempt,
    read_call_log,
    run_cost,
    scores_by_query,
)
from secondpass.document_texts import read_document_texts
from secondpass.record import StaleFileError, check_record, command_hint, save_record
from secondpass.runs import (
    Run,
    ScoredCandidate,
    rank_keeping_order,
    read_run,
    write_run,
)
from secondpass.variant_runs import VariantRun, legacy_run

if TYPE_CHECKING:
    # `variants.py` imports `VariantAdapter` from this module.
    from secondpass.variants import Variant

# The seam retries a failed Call up to 3 times. Why the seam retries:
# docs/adr/0003-variant-seam-owns-timing-and-retries.md.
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
    now: Callable[[], datetime]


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
    timing: _Timing,
) -> dict[str, float]:
    """Make one attempt, log it, and return the scores.

    Raise `CallFailedError` when the attempt fails.
    """
    started_at = timing.now().isoformat()
    start = timing.clock()
    try:
        result = variant.score(call.query, call.doc_ids, call.texts)
    except CallFailedError as err:
        usage = err.usage or Usage(cost=None)
        failed = Attempt(
            call.query_id, timing.clock() - start, err.status, usage, None, started_at
        )
        append_attempt(call_log, failed)
        raise
    scores = dict(zip(call.doc_ids, map(float, result.scores), strict=True))
    seconds = timing.clock() - start
    append_attempt(
        call_log,
        Attempt(call.query_id, seconds, OK, result.usage, scores, started_at),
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
            return _attempt_once(variant, call, call_log, timing)
        except CallFailedError as err:
            if not err.retryable:
                raise
            timing.wait(_seconds_to_wait(err, retry))
    return _attempt_once(variant, call, call_log, timing)


def rerank(
    first_stage: Run,
    queries: Mapping[str, str],
    document_texts: Mapping[str, str],
    load_variant: Callable[[], VariantAdapter],
    call_log: Path,
    after_query: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
    wait: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Run:
    """Score the Candidates of each Query and sort them by the new score.

    Tied scores keep the First stage order. The scores in the Run change by the
    smallest step to make that so (see `rank_keeping_order`). The Call log keeps
    the raw scores.

    A Query with a successful attempt in the Call log is not called again. The
    Variant is loaded only when a Query is left to call.
    """
    timing = _Timing(clock, wait, now)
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


def rerank_hint(subset: str, variant: "Variant", passes: int | None = None) -> str:
    """The command that makes the Run of a Variant."""
    passes_option = "" if passes is None else f" --passes {passes}"
    command = f"secondpass rerank --subset {subset} --variant {variant.name}"
    return f"`{command}{passes_option}`"


def _first_stage_files(subset: str, variant: "Variant") -> tuple[Path, Path]:
    """The First stage Run of a Variant and the text of its Candidates."""
    return (
        paths.run_file(subset, variant.first_stage),
        paths.document_texts_file(subset, variant.first_stage),
    )


def has_first_stage_files(subset: str, variant: "Variant") -> bool:
    """Whether the First stage Run of a Variant and its document texts exist."""
    return all(path.exists() for path in _first_stage_files(subset, variant))


def _variant_record(subset: str, variant: "Variant") -> dict[str, object]:
    return variant.record(*_first_stage_files(subset, variant))


def check_variant_run(
    subset: str, variant: "Variant", run: VariantRun | None = None
) -> None:
    """Raise `StaleFileError` if the existing Run of `variant` is stale.

    A Run whose First stage files are missing is not stale, so the message asks for
    `retrieve` and does not ask to delete the Run.
    """
    path = (run or legacy_run(subset, variant.name)).path
    if not has_first_stage_files(subset, variant):
        raise StaleFileError(
            f"{path} needs its first stage. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    check_record(
        path,
        _variant_record(subset, variant),
        path_to_delete=path,
        command=rerank_hint(subset, variant),
    )


def _check_call_log(run: VariantRun, record: dict[str, object], command: str) -> None:
    """Raise `StaleFileError` if the Call log of a stopped Run has other settings."""
    call_log = run.call_log
    if call_log.exists():
        check_record(call_log, record, path_to_delete=call_log, command=command)


def variant_run_is_current(
    subset: str, variant: "Variant", run: VariantRun | None = None
) -> bool:
    """Whether a current Run of the Variant exists, so there is nothing to make.

    It checks the files before any slow work and writes nothing. Raise
    `StaleFileError` for a stale Run or for a Call log of other settings.
    """
    run = run or legacy_run(subset, variant.name)
    if run.path.exists():
        check_variant_run(subset, variant, run)
        return True
    _check_call_log(run, _variant_record(subset, variant), rerank_hint(subset, variant))
    return False


class _TimedLoad:
    """Loads the Variant and times the load, if the load happens at all.

    The load time is reported only for a Variant with a `model_is_cached` hook
    whose model was in the cache before the load, because a first load includes
    the download. `seconds` stays `None` otherwise.
    """

    def __init__(
        self,
        variant: "Variant",
        load_variant: Callable[[], VariantAdapter],
        clock: Callable[[], float],
    ) -> None:
        self._variant = variant
        self._load_variant = load_variant
        self._clock = clock
        self.seconds: float | None = None
        self.loaded = False

    def __call__(self) -> VariantAdapter:
        is_cached = self._variant.model_is_cached
        was_cached = is_cached is not None and is_cached()
        start = self._clock()
        adapter = self._load_variant()
        self.loaded = True
        if was_cached:
            self.seconds = self._clock() - start
        return adapter


def make_variant_run(
    subset: str,
    variant: "Variant",
    queries: Mapping[str, str],
    load_variant: Callable[[], VariantAdapter],
    after_query: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
    *,
    run: VariantRun | None = None,
) -> float | None:
    """Make the Run of a Variant over its First stage Run, and return its cost.

    The cost is `None` when it is unknown. The Call log is checked before any slow
    work. A fresh Call log starts without any previous measurements. If this
    invocation loads the Variant, it saves measurements before writing the Run.
    The run file is last, after its record. `after_query` is called after each
    Query. `clock` times the load of the Variant.

    Raise `StaleFileError` for a Call log of other settings. Raise
    `CallFailedError` or `MissingApiKeyError` when a Call cannot be made. The Call
    log keeps the finished Queries then.
    """
    files = run or legacy_run(subset, variant.name)
    record = _variant_record(subset, variant)
    _check_call_log(files, record, rerank_hint(subset, variant))
    call_log = files.call_log
    measurements_path = files.measurements
    if not call_log.exists():
        measurements_path.unlink(missing_ok=True)
        # A new Call log gets its record before the first Call.
        save_record(call_log, record)
    first_stage_path, document_texts_path = _first_stage_files(subset, variant)
    first_stage = read_run(first_stage_path)
    document_texts = read_document_texts(document_texts_path)
    load = _TimedLoad(variant, load_variant, clock)
    ranked = rerank(
        first_stage,
        queries,
        document_texts,
        load,
        call_log,
        after_query=after_query,
    )
    if load.loaded:
        variant_measurements.measure_variant(variant.torch_device, load.seconds).save(
            measurements_path
        )
    save_record(files.path, record)
    write_run(files.path, ranked, tag=variant.name)
    return run_cost(read_call_log(call_log))


def read_variant_cost(subset: str, name: str) -> float | None:
    """The cost of a Variant Run, from its Call log. `None` if it is unknown."""
    return run_cost(read_call_log(paths.call_log_file(subset, name)))
