"""The Call log: old lines still load, and a new line round-trips."""

import json
from pathlib import Path

from secondpass.call_log import Attempt, Usage, append_attempt, read_call_log

OLD_LINE = {
    "query_id": "q1",
    "seconds": 0.5,
    "status": "ok",
    "cost": 0.001,
    "search_units": None,
    "total_tokens": 20,
    "scores": {"d1": 0.5},
}


def test_a_line_without_cached_tokens_loads_with_none(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(json.dumps(OLD_LINE) + "\n")

    [attempt] = read_call_log(path)

    assert attempt.usage == Usage(cost=0.001, total_tokens=20)
    assert attempt.usage.cached_tokens is None


def test_cached_tokens_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    attempt = Attempt(
        "q1",
        0.5,
        "ok",
        Usage(0.001, None, 20, 12),
        {"d1": 0.5},
        "2026-12-18T10:00:00+00:00",
    )

    append_attempt(path, attempt)

    assert read_call_log(path) == [attempt]


def test_a_line_without_started_at_loads_with_none(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(json.dumps(OLD_LINE) + "\n")

    [attempt] = read_call_log(path)

    assert attempt.started_at is None


def test_started_at_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    attempt = Attempt(
        "q1", 0.5, "ok", Usage(0.001), {"d1": 0.5}, "2026-12-18T10:00:00+00:00"
    )

    append_attempt(path, attempt)

    assert json.loads(path.read_text())["started_at"] == "2026-12-18T10:00:00+00:00"
    assert read_call_log(path) == [attempt]
