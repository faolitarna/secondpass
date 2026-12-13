from collections.abc import Mapping
from pathlib import Path

import pytest

from secondpass import paths
from secondpass.first_stage import (
    FirstStageError,
    Measurements,
    read_measurements,
    write_first_stages,
)
from secondpass.passages import read_passages, write_passages
from secondpass.runs import Run, ScoredCandidate, read_run

QUERIES = {"q1": "first query", "q2": "second query"}


class FakeStage:
    """A First stage that returns a fixed Run and counts how often it is asked."""

    def __init__(
        self, name: str, run: Run, measurements: Measurements | None = None
    ) -> None:
        self.name = name
        self.run = run
        self.calls = 0
        self._measurements = measurements

    def record(self, queries: Mapping[str, str], k: int) -> dict[str, object]:
        return {"candidates": k}

    def retrieve(self, queries: Mapping[str, str], k: int) -> Run:
        self.calls += 1
        return self.run

    def measurements(self) -> Measurements | None:
        return self._measurements


class FakeCollection:
    """Gives the text of each wanted Document and records each pass."""

    def __init__(self) -> None:
        self.passes: list[set[str]] = []

    def __call__(self, doc_ids: set[str]) -> dict[str, str]:
        self.passes.append(doc_ids)
        return {doc_id: f"text of {doc_id}" for doc_id in doc_ids}


def _run(*doc_ids: str) -> Run:
    candidates = [ScoredCandidate(d, float(10 - i)) for i, d in enumerate(doc_ids)]
    return {"q1": candidates, "q2": candidates}


def test_each_run_is_written_with_the_passages_of_its_own_candidates(
    data_in: Path,
) -> None:
    collection = FakeCollection()
    stages = [FakeStage("one", _run("d1", "d2")), FakeStage("two", _run("d2", "d3"))]

    write_first_stages(stages, "development", QUERIES, 100, collection)

    assert read_run(paths.run_file("development", "two")) == _run("d2", "d3")
    assert read_passages(paths.passages_file("development", "one")) == {
        "d1": "text of d1",
        "d2": "text of d2",
    }
    assert read_passages(paths.passages_file("development", "two")) == {
        "d2": "text of d2",
        "d3": "text of d3",
    }
    assert collection.passes == [{"d1", "d2", "d3"}]


def test_the_measurements_of_a_stage_are_kept_with_its_run(data_in: Path) -> None:
    measured = Measurements(indexing_seconds=12.5, peak_memory_bytes=3_000_000)
    stages = [
        FakeStage("measured", _run("d1"), measured),
        FakeStage("unmeasured", _run("d1")),
    ]

    write_first_stages(stages, "development", QUERIES, 100, FakeCollection())

    assert read_measurements("development", "measured") == measured
    assert read_measurements("development", "unmeasured") is None


def test_an_existing_run_is_kept_and_its_missing_passages_are_fetched(
    data_in: Path,
) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stages([stage], "development", QUERIES, 100, FakeCollection())
    paths.passages_file("development", "one").unlink()
    collection = FakeCollection()

    write_first_stages([stage], "development", QUERIES, 100, collection)

    assert stage.calls == 1
    assert collection.passes == [{"d1"}]


def test_passages_that_do_not_cover_the_run_are_fetched_again(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1", "d2"))
    write_first_stages([stage], "development", QUERIES, 100, FakeCollection())
    write_passages(paths.passages_file("development", "one"), {"d1": "text of d1"})

    write_first_stages([stage], "development", QUERIES, 100, FakeCollection())

    assert set(read_passages(paths.passages_file("development", "one"))) == {"d1", "d2"}


def test_nothing_is_fetched_when_every_output_exists(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stages([stage], "development", QUERIES, 100, FakeCollection())
    collection = FakeCollection()

    runs, kept = write_first_stages([stage], "development", QUERIES, 100, collection)

    assert collection.passes == []
    assert runs == {"one": _run("d1")}
    assert kept == ["one"]


def test_runs_keep_the_order_of_the_stages_when_only_a_later_one_exists(
    data_in: Path,
) -> None:
    second = FakeStage("two", _run("d2"))
    write_first_stages([second], "development", QUERIES, 100, FakeCollection())

    runs, kept = write_first_stages(
        [FakeStage("one", _run("d1")), second],
        "development",
        QUERIES,
        100,
        FakeCollection(),
    )

    assert list(runs) == ["one", "two"]
    assert kept == ["two"]


def test_a_query_without_candidates_stops_the_run_from_being_written(
    data_in: Path,
) -> None:
    stage = FakeStage("one", {"q1": [ScoredCandidate("d1", 1.0)]})

    with pytest.raises(FirstStageError, match="q2"):
        write_first_stages([stage], "development", QUERIES, 100, FakeCollection())

    assert not paths.run_file("development", "one").exists()


def test_a_document_missing_from_the_collection_writes_no_run(data_in: Path) -> None:
    with pytest.raises(FirstStageError, match="d1"):
        write_first_stages(
            [FakeStage("one", _run("d1"))], "development", QUERIES, 100, lambda ids: {}
        )

    assert not paths.run_file("development", "one").exists()
