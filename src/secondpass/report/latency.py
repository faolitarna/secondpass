"""The latency of a Variant Run, from its Call log.

The latency of a Query is the `seconds` of its successful attempt. A failed
attempt and the wait before a retry are not in it; `retries` counts them apart.
The first Query of the Call log is the cold start: it is shown apart, and p50
and p95 leave it out.
"""

import statistics
from dataclasses import dataclass
from datetime import UTC, datetime

from secondpass.variants.call_log import OK, Attempt
from secondpass.variants.measurements import VariantMeasurements

LATENCY_LAYOUT = (
    ("Run", "left"),
    ("n", "right"),
    ("p50", "right"),
    ("p95", "right"),
    ("cold start", "right"),
    ("retries", "right"),
    ("load time", "right"),
    ("hardware", "left"),
    ("UTC window", "left"),
)
LATENCY_COLUMNS = tuple(header for header, _ in LATENCY_LAYOUT)

LATENCY_NOTE = (
    "Only the successful attempt of a Query counts. "
    "The table counts retries separately. "
    "The first Query is the cold start. The n, p50, and p95 columns exclude it. "
    "Load time covers only cached model loads."
)


@dataclass(frozen=True)
class Latency:
    """The latency of one Variant Run.

    `query_count` is the number of Queries behind `p50` and `p95`, so it leaves out
    the cold start. `first_started_at` and `last_started_at` are the first and the
    last start time in the Call log, as UTC ISO 8601 strings. Each value is `None`
    when the log has nothing to give it.
    """

    query_count: int
    p50: float | None
    p95: float | None
    cold_start_seconds: float | None
    retries: int
    first_started_at: str | None
    last_started_at: str | None
    warm_seconds: tuple[float, ...] = ()


def percentiles(values: list[float]) -> tuple[float | None, float | None]:
    """p50 and p95 by the inclusive method.

    `statistics.quantiles` needs two values. One value is both percentiles, and no
    value gives `None`.
    """
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    cut_points = statistics.quantiles(values, n=100, method="inclusive")
    return cut_points[49], cut_points[94]


def latency_of(attempts: list[Attempt]) -> Latency:
    """The latency of the Run behind a Call log, from its attempts in log order."""
    seconds_by_query: dict[str, float] = {}
    for attempt in attempts:
        if attempt.status == OK:
            seconds_by_query.setdefault(attempt.query_id, attempt.seconds)
    cold_start_query = attempts[0].query_id if attempts else None
    cold_start = seconds_by_query.pop(cold_start_query, None)
    p50, p95 = percentiles(list(seconds_by_query.values()))
    start_times = [
        attempt.started_at for attempt in attempts if attempt.started_at is not None
    ]
    return Latency(
        warm_seconds=tuple(seconds_by_query.values()),
        query_count=len(seconds_by_query),
        p50=p50,
        p95=p95,
        cold_start_seconds=cold_start,
        retries=sum(attempt.status != OK for attempt in attempts),
        first_started_at=start_times[0] if start_times else None,
        last_started_at=start_times[-1] if start_times else None,
    )


@dataclass(frozen=True)
class LatencyRow:
    """What the latency report shows for one Variant Run, by its Evaluation name."""

    run_name: str
    latency: Latency
    measurements: VariantMeasurements | None
    cost: float | None = None


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f} s"


def _hardware(measurements: VariantMeasurements | None) -> str:
    if measurements is None:
        return "-"
    macos = None if measurements.macos is None else f"macOS {measurements.macos}"
    parts = [measurements.chip, macos, measurements.torch_device]
    known = [part for part in parts if part is not None]
    return ", ".join(known) or "-"


def _window(first: str | None, last: str | None) -> str:
    if first is None or last is None:
        return "-"
    start = datetime.fromisoformat(first).astimezone(UTC)
    end = datetime.fromisoformat(last).astimezone(UTC)
    end_format = "%H:%M:%S" if end.date() == start.date() else "%Y-%m-%d %H:%M:%S"
    return f"{start:%Y-%m-%d %H:%M:%S} to {end:{end_format}}"


def latency_cells(row: LatencyRow) -> list[str]:
    """The text of the cells after the Run label, in the order of `LATENCY_COLUMNS`.

    The caller names the Run, because only it knows the label of the Run.
    """
    latency = row.latency
    load_seconds = row.measurements.load_seconds if row.measurements else None
    return [
        str(latency.query_count),
        _seconds(latency.p50),
        _seconds(latency.p95),
        _seconds(latency.cold_start_seconds),
        str(latency.retries),
        _seconds(load_seconds),
        _hardware(row.measurements),
        _window(latency.first_started_at, latency.last_started_at),
    ]
