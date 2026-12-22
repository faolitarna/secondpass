from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest

from secondpass.shared import paths
from secondpass.shared.document_texts import write_document_texts
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError
from secondpass.shared.runs import ScoredCandidate, read_run, write_run
from secondpass.variants import measurements
from secondpass.variants.adapter import CallFailedError, Scores, VariantAdapter
from secondpass.variants.call_log import Usage, read_call_log, run_cost
from secondpass.variants.catalog import Variant, VariantName
from secondpass.variants.measurements import VariantMeasurements
from secondpass.variants.rerank import (
    BACKOFF_SECONDS,
    RerankInputs,
    RerankJob,
    Timing,
    make_variant_run,
    rerank,
)
from secondpass.variants.runs import VariantRun, current_folder, rerank_hint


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
        RerankInputs(FIRST_STAGE, {"q1": "query"}, DOCUMENT_TEXTS),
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
        RerankInputs(FIRST_STAGE, {"q1": "what is bm25"}, DOCUMENT_TEXTS),
        lambda: variant,
        tmp_path / "c",
    )

    assert variant.queries == ["what is bm25"]


def test_rerank_logs_each_call_with_its_time_cost_and_scores(tmp_path: Path) -> None:
    ticks = iter([10.0, 12.5])
    call_log = tmp_path / "v.calls.jsonl"

    rerank(
        RerankInputs(FIRST_STAGE, {"q1": "query"}, DOCUMENT_TEXTS),
        LengthVariant,
        call_log,
        timing=Timing(clock=lambda: next(ticks)),
    )

    [attempt] = read_call_log(call_log)
    assert attempt.query_id == "q1"
    assert attempt.seconds == 2.5
    assert attempt.status == "ok"
    assert attempt.usage.cost == 0.001
    assert attempt.usage.search_units == 1
    assert attempt.usage.total_tokens == 20
    assert attempt.scores == {"short": 1.0, "long": 6.0, "mid": 3.0}


def _fake_now(*times: str) -> Callable[[], datetime]:
    """A clock that returns the given UTC times in order."""
    ticks = iter(datetime.fromisoformat(time) for time in times)
    return lambda: next(ticks)


def test_rerank_logs_the_utc_start_of_each_attempt(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    variant = FlakyVariant(_rate_limited())

    rerank(
        RerankInputs(FIRST_STAGE, {"q1": "query"}, DOCUMENT_TEXTS),
        lambda: variant,
        call_log,
        timing=Timing(
            wait=lambda seconds: None,
            now=_fake_now("2026-12-18T10:00:00+00:00", "2026-12-18T10:00:05+00:00"),
        ),
    )

    started = [attempt.started_at for attempt in read_call_log(call_log)]
    assert started == ["2026-12-18T10:00:00+00:00", "2026-12-18T10:00:05+00:00"]


def test_the_default_start_time_is_the_current_utc_time(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    before = datetime.now(UTC)

    rerank(
        RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS), LengthVariant, call_log
    )

    [attempt] = read_call_log(call_log)
    assert attempt.started_at is not None
    started = datetime.fromisoformat(attempt.started_at)
    assert before.timestamp() <= started.timestamp() <= datetime.now(UTC).timestamp()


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

    rerank(RerankInputs(FIRST_STAGE, queries, DOCUMENT_TEXTS), LengthVariant, call_log)
    resumed = LengthVariant()
    run = rerank(
        RerankInputs(first_stage, queries, DOCUMENT_TEXTS), lambda: resumed, call_log
    )

    assert resumed.queries == ["second"]
    assert run["q1"] == run["q2"]
    assert len(read_call_log(call_log)) == 2


def test_rerank_retries_and_waits_as_the_response_asks(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    variant = FlakyVariant(_rate_limited(retry_after=7.0), _rate_limited())
    waits: list[float] = []

    run = rerank(
        RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS),
        lambda: variant,
        call_log,
        timing=Timing(wait=waits.append),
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
            RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS),
            lambda: variant,
            call_log,
            timing=Timing(wait=lambda seconds: None),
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
            RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS),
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
        rerank(
            RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS),
            lambda: variant,
            call_log,
        )

    assert [attempt.status for attempt in read_call_log(call_log)] == ["402"]


def test_a_run_without_a_call_log_has_an_unknown_cost() -> None:
    assert run_cost([]) is None


def test_rerank_does_not_load_the_variant_when_every_query_is_logged(
    tmp_path: Path,
) -> None:
    call_log = tmp_path / "v.calls.jsonl"
    rerank(
        RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS), LengthVariant, call_log
    )

    def must_not_load() -> LengthVariant:
        raise AssertionError("The Variant was loaded.")

    run = rerank(
        RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS), must_not_load, call_log
    )

    assert run["q1"][0].doc_id == "long"


def test_rerank_gives_the_variant_the_document_ids_in_first_stage_order(
    tmp_path: Path,
) -> None:
    variant = LengthVariant()

    rerank(
        RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS),
        lambda: variant,
        tmp_path / "c",
    )

    assert variant.doc_ids == [["short", "long", "mid"]]


class SameScoreVariant:
    """A fake Variant that gives every document the same score."""

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        return Scores([1.0] * len(doc_ids), Usage(cost=None))


def test_rerank_keeps_the_first_stage_order_of_tied_scores(tmp_path: Path) -> None:
    call_log = tmp_path / "v.calls.jsonl"

    run = rerank(
        RerankInputs(FIRST_STAGE, {"q1": "q"}, DOCUMENT_TEXTS),
        SameScoreVariant,
        call_log,
    )

    assert [candidate.doc_id for candidate in run["q1"]] == ["short", "long", "mid"]
    scores = [candidate.score for candidate in run["q1"]]
    assert scores[0] > scores[1] > scores[2]
    attempt = read_call_log(call_log)[0]
    assert attempt.scores == {"short": 1.0, "long": 1.0, "mid": 1.0}


FIRST_STAGE_NAME = "first"
SUBSET = "development"
TWO_QUERIES = {"q1": "first query", "q2": "second query"}


def _write_first_stage_files() -> None:
    first_stage = {query_id: FIRST_STAGE["q1"] for query_id in TWO_QUERIES}
    write_run(
        paths.run_file(SUBSET, FIRST_STAGE_NAME), first_stage, tag=FIRST_STAGE_NAME
    )
    write_document_texts(
        paths.document_texts_file(SUBSET, FIRST_STAGE_NAME), DOCUMENT_TEXTS
    )


def _variant(
    adapter: VariantAdapter,
    record: dict[str, object] | None = None,
    torch_device: Callable[[], str] | None = None,
    model_is_cached: Callable[[], bool] | None = None,
) -> Variant:
    settings = record if record is not None else {"model": "m"}
    return Variant(
        VariantName.local_bge,
        FIRST_STAGE_NAME,
        lambda *inputs: settings,
        lambda: adapter,
        torch_device,
        model_is_cached,
    )


def _run() -> VariantRun:
    """The one Run that these tests make."""
    run_id = "run-0001-" + "0" * 32
    folder = current_folder(SUBSET, VariantName.local_bge) / run_id
    return VariantRun(VariantName.local_bge, folder / f"{run_id}.run", 1)


def _make_run(variant: Variant, adapter: VariantAdapter) -> float | None:
    return make_variant_run(
        RerankJob(SUBSET, variant, TWO_QUERIES),
        _run(),
        lambda: adapter,
    )


def test_make_variant_run_reranks_the_candidates_of_the_first_stage_run(
    data_in: Path,
) -> None:
    _write_first_stage_files()
    variant = _variant(LengthVariant())

    cost = _make_run(variant, LengthVariant())

    reranked = read_run(_run().path)
    assert set(reranked) == set(TWO_QUERIES)
    assert [candidate.doc_id for candidate in reranked["q1"]] == [
        "long",
        "mid",
        "short",
    ]
    assert cost == pytest.approx(0.002)


def test_document_texts_without_a_candidate_stop_the_first_run(data_in: Path) -> None:
    _write_first_stage_files()
    texts_file = paths.document_texts_file(SUBSET, FIRST_STAGE_NAME)
    texts_file.write_text("")

    with pytest.raises(InvalidDataError, match=texts_file.name):
        _make_run(_variant(LengthVariant()), LengthVariant())


@pytest.fixture
def known_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measurements, "detect_chip", lambda: "Test chip")
    monkeypatch.setattr(measurements, "detect_macos", lambda: "15.1")


def _load_clock(*times: float) -> Callable[[], float]:
    ticks = iter(times)
    return lambda: next(ticks)


def _make_run_timed(variant: Variant, *times: float) -> None:
    make_variant_run(
        RerankJob(SUBSET, variant, TWO_QUERIES),
        _run(),
        lambda: LengthVariant(),
        clock=_load_clock(*times),
    )


def test_a_variant_without_hooks_has_no_load_time_and_no_device(
    data_in: Path, known_hardware: None
) -> None:
    _write_first_stage_files()
    variant = _variant(LengthVariant())

    _make_run_timed(variant, 1.0, 3.5)

    assert VariantMeasurements.load(_run().measurements) == VariantMeasurements(
        "Test chip", "15.1", None, None
    )


def test_a_cached_model_has_a_load_time_and_a_device(
    data_in: Path, known_hardware: None
) -> None:
    _write_first_stage_files()
    variant = _variant(
        LengthVariant(), torch_device=lambda: "mps", model_is_cached=lambda: True
    )

    _make_run_timed(variant, 1.0, 3.5)

    assert VariantMeasurements.load(_run().measurements) == VariantMeasurements(
        "Test chip", "15.1", "mps", 2.5
    )


def test_a_model_that_was_not_cached_has_no_load_time(
    data_in: Path, known_hardware: None
) -> None:
    _write_first_stage_files()
    variant = _variant(
        LengthVariant(), torch_device=lambda: "mps", model_is_cached=lambda: False
    )

    _make_run_timed(variant, 1.0, 3.5)

    assert VariantMeasurements.load(_run().measurements) == VariantMeasurements(
        "Test chip", "15.1", "mps", None
    )


def test_the_cache_is_checked_before_the_model_loads(
    data_in: Path, known_hardware: None
) -> None:
    _write_first_stage_files()
    events: list[str] = []

    def is_cached() -> bool:
        events.append("cache check")
        return True

    def load() -> LengthVariant:
        events.append("load")
        return LengthVariant()

    variant = _variant(LengthVariant(), model_is_cached=is_cached)

    make_variant_run(
        RerankJob(SUBSET, variant, TWO_QUERIES),
        _run(),
        load,
    )

    assert events == ["cache check", "load"]


def test_replaying_a_complete_call_log_keeps_all_measurements(
    data_in: Path, monkeypatch: pytest.MonkeyPatch, known_hardware: None
) -> None:
    _write_first_stage_files()
    variant = _variant(
        LengthVariant(), torch_device=lambda: "mps", model_is_cached=lambda: True
    )
    _make_run_timed(variant, 1.0, 3.5)
    _run().path.unlink()
    monkeypatch.setattr(measurements, "detect_chip", lambda: "Other chip")
    monkeypatch.setattr(measurements, "detect_macos", lambda: "16.0")

    make_variant_run(
        RerankJob(SUBSET, variant, TWO_QUERIES),
        _run(),
        lambda: LengthVariant(),
    )

    assert VariantMeasurements.load(_run().measurements) == VariantMeasurements(
        "Test chip", "15.1", "mps", 2.5
    )


def test_a_fresh_call_log_clears_old_measurements_before_making_calls(
    data_in: Path, known_hardware: None
) -> None:
    _write_first_stage_files()
    variant = _variant(
        LengthVariant(), torch_device=lambda: "mps", model_is_cached=lambda: True
    )
    _make_run_timed(variant, 1.0, 3.5)
    _run().path.unlink()
    call_log = _run().call_log
    call_log.unlink()

    def load_fresh() -> LengthVariant:
        assert VariantMeasurements.load(_run().measurements) is None
        return LengthVariant()

    def stop_after_last_query() -> None:
        if len(read_call_log(call_log)) == len(TWO_QUERIES):
            raise RuntimeError("interrupted before writing the Run")

    with pytest.raises(RuntimeError, match="interrupted before writing the Run"):
        make_variant_run(
            RerankJob(SUBSET, variant, TWO_QUERIES),
            _run(),
            load_fresh,
            after_query=stop_after_last_query,
            clock=_load_clock(4.0, 5.0),
        )

    assert not _run().path.exists()
    assert VariantMeasurements.load(_run().measurements) == VariantMeasurements(
        "Test chip", "15.1", "mps", 1.0
    )

    make_variant_run(
        RerankJob(SUBSET, variant, TWO_QUERIES),
        _run(),
        LengthVariant,
    )

    assert _run().path.exists()
    assert VariantMeasurements.load(_run().measurements) == VariantMeasurements(
        "Test chip", "15.1", "mps", 1.0
    )


def test_make_variant_run_reports_each_finished_query(data_in: Path) -> None:
    _write_first_stage_files()
    finished: list[str] = []

    make_variant_run(
        RerankJob(SUBSET, _variant(LengthVariant()), TWO_QUERIES),
        _run(),
        LengthVariant,
        after_query=lambda: finished.append("query"),
    )

    assert finished == ["query", "query"]


class StopsAtSecondQuery(LengthVariant):
    """A fake Variant whose second Call fails with an error that no retry fixes."""

    @override
    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        if len(self.queries) == 1:
            self.queries.append(query)
            raise CallFailedError("402", "Payment required", False, None)
        return super().score(query, doc_ids, document_texts)


def test_a_stopped_variant_run_resumes_from_its_call_log(data_in: Path) -> None:
    _write_first_stage_files()
    variant = _variant(LengthVariant())

    with pytest.raises(CallFailedError, match="Payment required"):
        _make_run(variant, StopsAtSecondQuery())

    assert not _run().path.exists()
    resumed = LengthVariant()

    cost = _make_run(variant, resumed)

    assert len(resumed.queries) == 1
    statuses = [a.status for a in read_call_log(_run().call_log)]
    assert statuses == ["ok", "402", "ok"]
    assert cost == pytest.approx(0.002)
    assert _run().path.exists()


def test_a_call_log_of_other_settings_is_stale(data_in: Path) -> None:
    _write_first_stage_files()
    variant = _variant(LengthVariant())
    with pytest.raises(CallFailedError):
        _make_run(variant, StopsAtSecondQuery())
    changed = _variant(LengthVariant(), {"model": "other"})
    untouched = LengthVariant()

    with pytest.raises(StaleFileError) as error:
        _make_run(changed, untouched)

    assert "calls.jsonl" in str(error.value)
    assert rerank_hint(SUBSET, changed) in str(error.value)
    assert untouched.queries == []


def test_a_stale_call_log_stops_before_the_variant_is_loaded(data_in: Path) -> None:
    _write_first_stage_files()
    with pytest.raises(CallFailedError):
        _make_run(_variant(LengthVariant()), StopsAtSecondQuery())

    def must_not_load() -> VariantAdapter:
        raise AssertionError("The Variant was loaded.")

    with pytest.raises(StaleFileError):
        make_variant_run(
            RerankJob(
                SUBSET, _variant(LengthVariant(), {"model": "other"}), TWO_QUERIES
            ),
            _run(),
            must_not_load,
        )


def test_the_cost_of_a_variant_run_is_unknown_when_a_response_has_no_cost(
    data_in: Path,
) -> None:
    _write_first_stage_files()
    variant = _variant(SameScoreVariant())

    assert _make_run(variant, SameScoreVariant()) is None
