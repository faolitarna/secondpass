import pytest

from secondpass.call_log import OK, Attempt, Usage
from secondpass.latency import Latency, LatencyRow, latency_cells, latency_of
from secondpass.variant_measurements import VariantMeasurements


def _attempt(
    query_id: str,
    seconds: float,
    status: str = OK,
    started_at: str | None = None,
) -> Attempt:
    scores = {"d1": 1.0} if status == OK else None
    return Attempt(query_id, seconds, status, Usage(cost=None), scores, started_at)


def _ok_log(seconds: list[float]) -> list[Attempt]:
    return [_attempt(f"q{index}", value) for index, value in enumerate(seconds)]


def test_the_first_query_is_the_cold_start_and_leaves_p50_and_p95_out() -> None:
    # After the cold start, 1..101 s: p50 is 51, and p95 is 96 (inclusive method).
    latency = latency_of(_ok_log([30.0, *[float(value) for value in range(1, 102)]]))

    assert latency.cold_start_seconds == 30.0
    assert latency.query_count == 101
    assert latency.p50 == 51.0
    assert latency.p95 == 96.0


def test_only_the_successful_attempt_counts_and_failures_are_retries() -> None:
    attempts = [
        _attempt("q0", 9.0),
        _attempt("q1", 0.1, status="429"),
        _attempt("q1", 0.2, status="timeout"),
        _attempt("q1", 1.0),
        _attempt("q2", 3.0),
    ]

    latency = latency_of(attempts)

    assert latency.retries == 2
    assert latency.query_count == 2
    assert latency.cold_start_seconds == 9.0
    assert latency.p50 == 2.0
    assert latency.p95 == pytest.approx(2.9)


def test_a_failed_first_line_is_a_retry_not_the_cold_start_value() -> None:
    attempts = [
        _attempt("q0", 0.1, status="429"),
        _attempt("q0", 7.0),
        _attempt("q1", 1.0),
    ]

    latency = latency_of(attempts)

    assert latency.cold_start_seconds == 7.0
    assert latency.retries == 1
    assert latency.query_count == 1


def test_a_cold_start_query_without_success_leaves_the_cold_start_unknown() -> None:
    attempts = [_attempt("q0", 0.1, status="500"), _attempt("q1", 1.0)]

    latency = latency_of(attempts)

    assert latency.cold_start_seconds is None
    assert latency.query_count == 1


def test_one_value_after_the_cold_start_is_both_percentiles() -> None:
    latency = latency_of(_ok_log([5.0, 2.0]))

    assert (latency.query_count, latency.p50, latency.p95) == (1, 2.0, 2.0)


def test_no_value_after_the_cold_start_gives_no_percentiles() -> None:
    latency = latency_of(_ok_log([5.0]))

    assert (latency.query_count, latency.p50, latency.p95) == (0, None, None)
    assert latency.cold_start_seconds == 5.0


def test_an_empty_log_has_nothing_to_report() -> None:
    assert latency_of([]) == Latency(0, None, None, None, 0, None, None)


def test_the_window_runs_from_the_first_to_the_last_start_that_is_known() -> None:
    attempts = [
        _attempt("q0", 1.0),
        _attempt("q1", 1.0, started_at="2026-12-18T10:00:00+00:00"),
        _attempt("q2", 1.0, started_at="2026-12-18T10:05:00+00:00"),
        _attempt("q3", 1.0),
    ]

    latency = latency_of(attempts)

    assert latency.first_started_at == "2026-12-18T10:00:00+00:00"
    assert latency.last_started_at == "2026-12-18T10:05:00+00:00"


def test_an_old_log_without_start_times_has_no_window() -> None:
    latency = latency_of(_ok_log([1.0, 2.0]))

    assert (latency.first_started_at, latency.last_started_at) == (None, None)


def test_cells_give_seconds_with_two_decimals_and_a_dash_for_unknown_values() -> None:
    row = LatencyRow("old-run", Latency(0, None, None, None, 0, None, None), None)

    assert latency_cells(row) == ["old-run", "0", "-", "-", "-", "0", "-", "-", "-"]


def test_cells_give_the_hardware_and_the_window_in_utc() -> None:
    latency = Latency(
        99,
        1.234,
        2.5,
        7.0,
        3,
        "2026-12-18T11:00:00.123456+01:00",
        "2026-12-18T10:09:30+00:00",
    )
    measurements = VariantMeasurements("Apple M2 Pro", "26.1", "mps", 4.5)

    cells = latency_cells(LatencyRow("local-bge", latency, measurements))

    assert cells == [
        "local-bge",
        "99",
        "1.23 s",
        "2.50 s",
        "7.00 s",
        "3",
        "4.50 s",
        "Apple M2 Pro, macOS 26.1, mps",
        "2026-12-18 10:00:00 to 10:09:30",
    ]


def test_the_hardware_leaves_out_what_the_measurements_do_not_have() -> None:
    measurements = VariantMeasurements("Apple M2 Pro", None, None, None)

    cells = latency_cells(
        LatencyRow("run", Latency(0, None, None, None, 0, None, None), measurements)
    )

    assert cells[7] == "Apple M2 Pro"
