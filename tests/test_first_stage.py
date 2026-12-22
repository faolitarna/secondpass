import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from secondpass.first_stage.retrieve import (
    FirstStageError,
    Measurements,
    check_first_stage_run,
    read_measurements,
    write_first_stage_runs,
)
from secondpass.shared import paths
from secondpass.shared.document_texts import read_document_texts
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError
from secondpass.shared.runs import Run, ScoredCandidate, read_run

QUERIES = {"q1": "first query", "q2": "second query"}


class FakeStage:
    """A First stage that returns a fixed Run and counts how often it is asked."""

    def __init__(
        self, name: str, run: Run, measurements: Measurements | None = None
    ) -> None:
        self.name = name
        self.run = run
        self.retrieve_count = 0
        self._measurements = measurements

    def run_record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        return {"candidates": candidate_count}

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
        self.retrieve_count += 1
        return self.run

    def measurements(self) -> Measurements | None:
        return self._measurements


class FakeCollection:
    """Gives the text of each wanted Document and records each pass."""

    def __init__(self) -> None:
        self.requested_doc_ids: list[set[str]] = []

    def __call__(self, doc_ids: set[str]) -> dict[str, str]:
        self.requested_doc_ids.append(doc_ids)
        return {doc_id: f"text of {doc_id}" for doc_id in doc_ids}


def _run(*doc_ids: str) -> Run:
    candidates = [
        ScoredCandidate(doc_id, float(10 - position))
        for position, doc_id in enumerate(doc_ids)
    ]
    return {"q1": candidates, "q2": candidates}


def test_each_run_is_written_with_the_document_texts_of_its_own_candidates(
    data_in: Path,
) -> None:
    collection = FakeCollection()
    stages = [FakeStage("one", _run("d1", "d2")), FakeStage("two", _run("d2", "d3"))]

    write_first_stage_runs(stages, "development", QUERIES, 100, collection)

    assert read_run(paths.run_file("development", "two")) == _run("d2", "d3")
    assert read_document_texts(paths.document_texts_file("development", "one")) == {
        "d1": "text of d1",
        "d2": "text of d2",
    }
    assert read_document_texts(paths.document_texts_file("development", "two")) == {
        "d2": "text of d2",
        "d3": "text of d3",
    }
    assert collection.requested_doc_ids == [{"d1", "d2", "d3"}]


def test_the_measurements_of_a_stage_are_kept_with_its_run(data_in: Path) -> None:
    measurements = Measurements(indexing_seconds=12.5, peak_memory_bytes=3_000_000)
    stages = [
        FakeStage("measured", _run("d1"), measurements),
        FakeStage("unmeasured", _run("d1")),
    ]

    write_first_stage_runs(stages, "development", QUERIES, 100, FakeCollection())

    assert read_measurements("development", "measured") == measurements
    assert read_measurements("development", "unmeasured") is None


def test_a_run_without_its_document_text_file_is_made_again(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())
    paths.document_texts_file("development", "one").unlink()
    collection = FakeCollection()

    _, kept_run_names = write_first_stage_runs(
        [stage], "development", QUERIES, 100, collection
    )

    assert kept_run_names == []
    assert stage.retrieve_count == 2
    assert collection.requested_doc_ids == [{"d1"}]


def test_nothing_is_fetched_when_every_output_exists(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())
    collection = FakeCollection()

    runs, kept_run_names = write_first_stage_runs(
        [stage], "development", QUERIES, 100, collection
    )

    assert collection.requested_doc_ids == []
    assert runs == {"one": _run("d1")}
    assert kept_run_names == ["one"]


def test_runs_keep_the_order_of_the_stages_when_only_a_later_one_exists(
    data_in: Path,
) -> None:
    second = FakeStage("two", _run("d2"))
    write_first_stage_runs([second], "development", QUERIES, 100, FakeCollection())

    runs, kept_run_names = write_first_stage_runs(
        [FakeStage("one", _run("d1")), second],
        "development",
        QUERIES,
        100,
        FakeCollection(),
    )

    assert list(runs) == ["one", "two"]
    assert kept_run_names == ["two"]


def test_a_query_without_candidates_stops_the_run_from_being_written(
    data_in: Path,
) -> None:
    stage = FakeStage("one", {"q1": [ScoredCandidate("d1", 1.0)]})

    with pytest.raises(FirstStageError, match="q2"):
        write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())

    assert not paths.run_file("development", "one").exists()


def test_a_document_missing_from_the_collection_writes_no_run(data_in: Path) -> None:
    with pytest.raises(FirstStageError, match="d1"):
        write_first_stage_runs(
            [FakeStage("one", _run("d1"))], "development", QUERIES, 100, lambda ids: {}
        )

    assert not paths.run_file("development", "one").exists()


def test_a_run_made_with_the_current_record_passes_the_check(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())

    check_first_stage_run(stage, "development", QUERIES, 100)


def test_a_run_made_with_another_record_is_stale_and_names_the_retrieve_command(
    data_in: Path,
) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())

    with pytest.raises(StaleFileError) as error:
        check_first_stage_run(stage, "development", QUERIES, 50)

    message = str(error.value)
    assert "candidates was 100, now 50" in message
    assert f"Delete {paths.run_file('development', 'one')}" in message
    assert "`secondpass retrieve --subset development`" in message


def test_a_run_without_a_record_is_stale(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())
    record_file = paths.run_file("development", "one")
    record_file.with_name(f"{record_file.name}.record.json").unlink()

    with pytest.raises(StaleFileError, match="no record"):
        check_first_stage_run(stage, "development", QUERIES, 100)


@pytest.mark.parametrize("content", ["{", "[]"], ids=["cut-off", "not-an-object"])
def test_a_damaged_record_is_invalid_and_not_stale(data_in: Path, content: str) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())
    run_file = paths.run_file("development", "one")
    record_file = run_file.with_name(f"{run_file.name}.record.json")
    record_file.write_text(content)

    with pytest.raises(InvalidDataError, match=record_file.name):
        check_first_stage_run(stage, "development", QUERIES, 100)


def test_a_stale_run_stops_the_write_before_any_slow_work(data_in: Path) -> None:
    stage = FakeStage("one", _run("d1"))
    write_first_stage_runs([stage], "development", QUERIES, 100, FakeCollection())
    collection = FakeCollection()

    with pytest.raises(StaleFileError):
        write_first_stage_runs([stage], "development", QUERIES, 50, collection)

    assert stage.retrieve_count == 1
    assert collection.requested_doc_ids == []


@pytest.mark.parametrize(
    "content",
    ["{", "[]", "{}", '{"indexing_seconds": 1, "peak_memory_bytes": 2, "extra": 3}'],
    ids=["cut-off", "not-an-object", "missing-fields", "unknown-field"],
)
def test_damaged_measurements_name_the_file(tmp_path: Path, content: str) -> None:
    path = tmp_path / "measurements.json"
    path.write_text(content)

    with pytest.raises(InvalidDataError, match=r"measurements\.json"):
        Measurements.load(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("indexing_seconds", "1"),
        ("indexing_seconds", -1),
        ("indexing_seconds", float("nan")),
        ("peak_memory_bytes", "1"),
        ("peak_memory_bytes", 0),
        ("peak_memory_bytes", 1.5),
        ("peak_memory_bytes", True),
    ],
)
def test_impossible_measurements_name_the_file_and_the_field(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "measurements.json"
    values = {"indexing_seconds": 12.5, "peak_memory_bytes": 3_000_000, field: value}
    path.write_text(json.dumps(values))

    with pytest.raises(InvalidDataError, match=rf"measurements\.json.*{field}"):
        Measurements.load(path)
