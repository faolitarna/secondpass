from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from secondpass.checked_runs import CANDIDATE_COUNT, read_checked_runs
from secondpass.first_stage.retrieve import (
    LOCAL_RUN_NAME,
    PUBLISHED_RUN_NAME,
    Measurements,
)
from secondpass.shared import paths
from secondpass.shared.document_texts import write_document_texts
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError, save_record
from secondpass.shared.runs import Run, ScoredCandidate, write_run
from secondpass.variants.adapter import Scores
from secondpass.variants.catalog import VARIANTS, Variant, VariantName
from secondpass.variants.runs import VariantRun, plan_runs

SUBSET = "development"
QUERIES = {"q1": "first query"}
VARIANT = VariantName.local_bge
VARIANT_RECORD: dict[str, object] = {"model": "m"}


class FakeStage:
    """A First stage whose record holds one setting and the Candidate count."""

    def __init__(self, name: str, setting: str = "current") -> None:
        self.name = name
        self._setting = setting

    def run_record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        return {"setting": self._setting, "candidates": candidate_count}

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
        raise AssertionError("A check of a Run does not search.")

    def measurements(self) -> Measurements | None:
        return None


class NoCalls:
    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        raise AssertionError("A check of a Run makes no Calls.")


STAGES = [FakeStage(LOCAL_RUN_NAME), FakeStage(PUBLISHED_RUN_NAME)]


def _run(*doc_ids: str) -> Run:
    return {
        "q1": [
            ScoredCandidate(doc_id, float(-position))
            for position, doc_id in enumerate(doc_ids)
        ]
    }


def _write_first_stage_run(name: str, run: Run, setting: str = "current") -> Path:
    path = paths.run_file(SUBSET, name)
    save_record(path, {"setting": setting, "candidates": CANDIDATE_COUNT})
    write_run(path, run, tag=name)
    write_document_texts(paths.document_texts_file(SUBSET, name), {})
    return path


@pytest.fixture
def variant(monkeypatch: pytest.MonkeyPatch) -> Variant:
    """A fake Variant in place of the local one, over the Run of our BM25."""
    fake = Variant(VARIANT, LOCAL_RUN_NAME, lambda *inputs: VARIANT_RECORD, NoCalls)
    monkeypatch.setitem(VARIANTS, VARIANT, fake)
    return fake


def _write_variant_run(variant: Variant, run: Run) -> VariantRun:
    variant_run = plan_runs(SUBSET, variant, run_count=1)[0].run
    save_record(variant_run.path, VARIANT_RECORD)
    write_run(variant_run.path, run, tag=variant.name)
    return variant_run


def test_fresh_runs_are_read_with_the_first_stage_in_the_order_of_the_stages(
    data_in: Path, variant: Variant
) -> None:
    _write_first_stage_run(PUBLISHED_RUN_NAME, _run("d3"))
    _write_first_stage_run(LOCAL_RUN_NAME, _run("d1", "d2"))
    variant_run = _write_variant_run(variant, _run("d2", "d1"))

    checked = read_checked_runs(SUBSET, QUERIES, STAGES)

    assert list(checked.runs.items()) == [
        (LOCAL_RUN_NAME, _run("d1", "d2")),
        (PUBLISHED_RUN_NAME, _run("d3")),
        (variant_run.id, _run("d2", "d1")),
    ]
    assert checked.variant_runs == {variant_run.id: variant_run}


def test_a_subset_without_run_files_has_no_runs(data_in: Path) -> None:
    checked = read_checked_runs(SUBSET, QUERIES, STAGES)

    assert checked.runs == {}
    assert checked.variant_runs == {}


def test_a_first_stage_run_of_other_settings_is_stale(data_in: Path) -> None:
    path = _write_first_stage_run(LOCAL_RUN_NAME, _run("d1"), setting="old")

    with pytest.raises(StaleFileError, match="setting was old, now current") as error:
        read_checked_runs(SUBSET, QUERIES, STAGES)

    assert f"Delete {path}" in str(error.value)


def test_a_run_file_that_no_command_writes_stops_without_asking_for_a_delete(
    data_in: Path,
) -> None:
    _write_first_stage_run(LOCAL_RUN_NAME, _run("d1"))
    write_run(paths.run_file(SUBSET, "stray"), {}, tag="stray")

    with pytest.raises(StaleFileError, match="stray") as error:
        read_checked_runs(SUBSET, QUERIES, STAGES)

    assert "Delete" not in str(error.value)


def test_a_variant_run_with_other_candidates_than_local_bm25_stops(
    data_in: Path, variant: Variant
) -> None:
    _write_first_stage_run(LOCAL_RUN_NAME, _run("d1", "d2"))
    variant_run = _write_variant_run(variant, _run("d1", "different"))

    with pytest.raises(InvalidDataError, match="Candidates differ") as error:
        read_checked_runs(SUBSET, QUERIES, STAGES)

    assert variant_run.id in str(error.value)
    assert "q1" in str(error.value)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("q1 Q0 d1", "expected 6 fields"),
        ("q1 Q0 d1 1 high tag", "the score 'high' is not a number"),
    ],
)
def test_a_malformed_run_file_stops_with_its_file_and_line(
    data_in: Path, line: str, message: str
) -> None:
    path = _write_first_stage_run(LOCAL_RUN_NAME, _run("d1"))
    path.write_text(f"{line}\n")

    with pytest.raises(InvalidDataError, match=message) as error:
        read_checked_runs(SUBSET, QUERIES, STAGES)

    assert f"{path}:1" in str(error.value)
