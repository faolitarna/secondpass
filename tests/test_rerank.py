from collections.abc import Sequence
from pathlib import Path
from typing import override

import pytest

from secondpass.call_log import read_call_log, run_cost
from secondpass.rerank import (
    BACKOFF_SECONDS,
    CallFailedError,
    Scores,
    Usage,
    rerank,
)
from secondpass.runs import ScoredCandidate


class LengthVariant:
    """A fake Variant: the longer document is the better one."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.doc_ids: list[Sequence[str]] = []

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        self.queries.append(query)
        self.doc_ids.append(doc_ids)
        return Scores(
            [float(len(text)) for text in document_texts],
            Usage(cost=0.001, search_units=1, total_tokens=20),
        )


FIRST_STAGE = {
    "q1": [
        ScoredCandidate("short", 9.0),
        ScoredCandidate("long", 5.0),
        ScoredCandidate("mid", 1.0),
    ]
}
DOCUMENT_TEXTS = {"short": "a", "mid": "abc", "long": "abcdef"}


def test_rerank_reorders_every_candidate_by_the_new_score(tmp_path: Path) -> None:
    run = rerank(
        FIRST_STAGE,
        {"q1": "query"},
        DOCUMENT_TEXTS,
        LengthVariant,
        tmp_path / "v.calls.jsonl",
    )

    assert run == {
        "q1": [
            ScoredCandidate("long", 6.0),
            ScoredCandidate("mid", 3.0),
            ScoredCandidate("short", 1.0),
        ]
    }


def test_rerank_gives_the_variant_the_query_text(tmp_path: Path) -> None:
    variant = LengthVariant()

    rerank(
        FIRST_STAGE,
        {"q1": "what is bm25"},
        DOCUMENT_TEXTS,
        lambda: variant,
        tmp_path / "c",
    )

    assert variant.queries == ["what is bm25"]


def test_rerank_logs_each_call_with_its_time_cost_and_scores(tmp_path: Path) -> None:
    ticks = iter([10.0, 12.5])
    call_log = tmp_path / "v.calls.jsonl"

    rerank(
        FIRST_STAGE,
        {"q1": "query"},
        DOCUMENT_TEXTS,
        LengthVariant,
        call_log,
        clock=lambda: next(ticks),
    )

    [attempt] = read_call_log(call_log)
    assert attempt.query_id == "q1"
    assert attempt.seconds == 2.5
    assert attempt.status == "ok"
    assert attempt.usage.cost == 0.001
    assert attempt.usage.search_units == 1
    assert attempt.usage.total_tokens == 20
    assert attempt.scores == {"short": 1.0, "long": 6.0, "mid": 3.0}


class FlakyVariant(LengthVariant):
    """Fails with the given errors first, then scores like LengthVariant."""

    def __init__(self, *failures: CallFailedError) -> None:
        super().__init__()
        self.failures = list(failures)

    @override
    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        if self.failures:
            self.queries.append(query)
            raise self.failures.pop(0)
        return super().score(query, doc_ids, document_texts)


def _rate_limited(retry_after: float | None = None) -> CallFailedError:
    return CallFailedError("429", "Too many requests", True, retry_after)


def test_rerank_resumes_from_the_queries_in_the_call_log(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    queries = {"q1": "first", "q2": "second"}
    first_stage = {**FIRST_STAGE, "q2": FIRST_STAGE["q1"]}

    rerank(FIRST_STAGE, queries, DOCUMENT_TEXTS, LengthVariant, call_log)
    resumed = LengthVariant()
    run = rerank(first_stage, queries, DOCUMENT_TEXTS, lambda: resumed, call_log)

    assert resumed.queries == ["second"]
    assert run["q1"] == run["q2"]
    assert len(read_call_log(call_log)) == 2


def test_rerank_retries_and_waits_as_the_response_asks(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    variant = FlakyVariant(_rate_limited(retry_after=7.0), _rate_limited())
    waits: list[float] = []

    run = rerank(
        FIRST_STAGE,
        {"q1": "q"},
        DOCUMENT_TEXTS,
        lambda: variant,
        call_log,
        wait=waits.append,
    )

    assert waits == [7.0, BACKOFF_SECONDS[1]]
    assert [attempt.status for attempt in read_call_log(call_log)] == [
        "429",
        "429",
        "ok",
    ]
    assert run["q1"][0].doc_id == "long"


def test_rerank_stops_after_three_retries(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    variant = FlakyVariant(*(_rate_limited() for _ in range(4)))

    with pytest.raises(CallFailedError):
        rerank(
            FIRST_STAGE,
            {"q1": "q"},
            DOCUMENT_TEXTS,
            lambda: variant,
            call_log,
            wait=lambda seconds: None,
        )

    assert len(read_call_log(call_log)) == 4


def test_rerank_logs_the_cost_of_an_answer_that_failed_a_check(
    tmp_path: Path,
) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    billed = Usage(cost=0.003, search_units=1, total_tokens=20)
    wrong_answer = CallFailedError("missing-index", "No score", False, None, billed)

    with pytest.raises(CallFailedError):
        rerank(
            FIRST_STAGE,
            {"q1": "q"},
            DOCUMENT_TEXTS,
            lambda: FlakyVariant(wrong_answer),
            call_log,
        )

    attempts = read_call_log(call_log)
    assert [attempt.usage.cost for attempt in attempts] == [0.003]
    assert run_cost(attempts) == 0.003


def test_rerank_stops_at_once_on_an_error_that_a_retry_cannot_fix(
    tmp_path: Path,
) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    no_credits = CallFailedError("402", "Payment required", False, None)
    variant = FlakyVariant(no_credits, _rate_limited())

    with pytest.raises(CallFailedError, match="Payment required"):
        rerank(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS, lambda: variant, call_log)

    assert [attempt.status for attempt in read_call_log(call_log)] == ["402"]


def test_a_run_without_a_call_log_has_an_unknown_cost() -> None:
    assert run_cost([]) is None


def test_rerank_does_not_load_the_variant_when_every_query_is_logged(
    tmp_path: Path,
) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    rerank(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS, LengthVariant, call_log)

    def must_not_load() -> LengthVariant:
        raise AssertionError("The Variant was loaded.")

    run = rerank(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS, must_not_load, call_log)

    assert run["q1"][0].doc_id == "long"


def test_rerank_gives_the_variant_the_document_ids_in_first_stage_order(
    tmp_path: Path,
) -> None:
    variant = LengthVariant()

    rerank(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS, lambda: variant, tmp_path / "c")

    assert variant.doc_ids == [["short", "long", "mid"]]


class SameScoreVariant:
    """A fake Variant that gives every document the same score."""

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        return Scores([1.0] * len(doc_ids), Usage(cost=None))


def test_rerank_keeps_the_first_stage_order_of_tied_scores(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"

    run = rerank(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS, SameScoreVariant, call_log)

    assert [candidate.doc_id for candidate in run["q1"]] == ["short", "long", "mid"]
    scores = [candidate.score for candidate in run["q1"]]
    assert scores[0] > scores[1] > scores[2]
    attempt = read_call_log(call_log)[0]
    assert attempt.scores == {"short": 1.0, "long": 1.0, "mid": 1.0}
