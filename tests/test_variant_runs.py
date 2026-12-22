from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import pytest

from secondpass.shared import paths
from secondpass.shared.document_texts import write_document_texts
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError, file_checksum, save_record
from secondpass.shared.runs import ScoredCandidate, write_run
from secondpass.variants.adapter import Scores
from secondpass.variants.catalog import Variant, VariantName
from secondpass.variants.runs import (
    VariantRun,
    completed_runs,
    current_folder,
    has_first_stage_files,
    plan_runs,
    rerank_hint,
    variant_record,
)

SUBSET = "development"
FIRST_STAGE_NAME = "first"
NAME = VariantName.local_bge


class NoCalls:
    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        raise AssertionError("A plan makes no Calls.")


def _variant(model: str = "m") -> Variant:
    return Variant(NAME, FIRST_STAGE_NAME, lambda *inputs: {"model": model}, NoCalls)


def _write_first_stage_files() -> None:
    write_run(
        paths.run_file(SUBSET, FIRST_STAGE_NAME),
        {"q1": [ScoredCandidate("d1", 1.0)]},
        tag=FIRST_STAGE_NAME,
    )
    write_document_texts(
        paths.document_texts_file(SUBSET, FIRST_STAGE_NAME), {"d1": "text"}
    )


def _finish(run: VariantRun, model: str = "m") -> None:
    """Write what `make_variant_run` leaves for a finished Run."""
    save_record(run.call_log, {"model": model})
    save_record(run.path, {"model": model})
    write_run(run.path, {}, tag=NAME)


def _plan(count: int | None, variant: Variant | None = None) -> list[VariantRun]:
    planned = plan_runs(SUBSET, variant or _variant(), count)
    return [entry.run for entry in planned]


def test_a_first_plan_makes_the_requested_runs_in_order(data_in: Path) -> None:
    _write_first_stage_files()

    planned = plan_runs(SUBSET, _variant(), 3)

    assert [entry.run.run_number for entry in planned] == [1, 2, 3]
    assert not any(entry.completed for entry in planned)
    for entry in planned:
        assert entry.run.path.parent.parent == current_folder(SUBSET, NAME)
        assert entry.run.id.startswith(f"run-000{entry.run.run_number}-")


def test_a_plan_without_a_count_keeps_the_runs_that_exist(data_in: Path) -> None:
    _write_first_stage_files()
    first = _plan(3)

    assert _plan(None) == first


def test_a_plan_without_a_count_and_without_runs_makes_one(data_in: Path) -> None:
    _write_first_stage_files()

    assert [run.run_number for run in _plan(None)] == [1]


def test_a_finished_run_is_completed_and_the_others_are_to_make(
    data_in: Path,
) -> None:
    _write_first_stage_files()
    first, _ = _plan(2)
    _finish(first)

    planned = plan_runs(SUBSET, _variant(), 2)

    assert [entry.completed for entry in planned] == [True, False]


def test_a_larger_count_keeps_the_existing_runs_and_adds_new_ones(
    data_in: Path,
) -> None:
    _write_first_stage_files()
    [first] = _plan(1)

    runs = _plan(3)

    assert runs[0] == first
    assert [run.run_number for run in runs] == [1, 2, 3]


def test_a_missing_run_number_is_made_again(data_in: Path) -> None:
    _write_first_stage_files()
    first, second, third = _plan(3)
    second.path.parent.rename(data_in / "moved")

    runs = _plan(None)

    assert [runs[0], runs[2]] == [first, third]
    assert runs[1].run_number == 2
    assert runs[1] != second


def test_a_count_below_the_existing_runs_stops(data_in: Path) -> None:
    _write_first_stage_files()
    _plan(3)

    with pytest.raises(StaleFileError, match="Move the folder"):
        _plan(2)


@pytest.mark.parametrize(
    "check_runs",
    [lambda variant: plan_runs(SUBSET, variant, 1), partial(completed_runs, SUBSET)],
    ids=["rerank", "evaluate"],
)
@pytest.mark.parametrize("file_of", [paths.run_file, paths.document_texts_file])
@pytest.mark.parametrize("content", ["{", ""], ids=["malformed", "emptied"])
def test_a_damaged_first_stage_file_is_named_and_not_the_run(
    data_in: Path,
    content: str,
    file_of: Callable[[str, str], Path],
    check_runs: Callable[[Variant], object],
) -> None:
    _write_first_stage_files()
    variant = Variant(
        NAME,
        FIRST_STAGE_NAME,
        lambda run_file, texts_file: {
            "first_stage_run": file_checksum(run_file),
            "document_texts": file_checksum(texts_file),
        },
        NoCalls,
    )
    [run] = _plan(1, variant)
    save_record(run.path, variant_record(SUBSET, variant))
    write_run(run.path, {}, tag=NAME)
    damaged_file = file_of(SUBSET, FIRST_STAGE_NAME)
    damaged_file.write_text(content)

    with pytest.raises(InvalidDataError, match=damaged_file.name) as error:
        check_runs(variant)

    assert run.id not in str(error.value)


def test_a_run_of_other_settings_stops_the_plan_with_the_hint(data_in: Path) -> None:
    _write_first_stage_files()
    [run] = _plan(1)
    _finish(run)

    with pytest.raises(StaleFileError) as error:
        _plan(1, _variant("other"))

    message = str(error.value)
    assert "model was m, now other" in message
    assert f"Delete {run.path}" in message
    assert "--runs 1" in message


def test_a_run_without_a_record_is_stale(data_in: Path) -> None:
    _write_first_stage_files()
    [run] = _plan(1)
    write_run(run.path, {}, tag=NAME)

    with pytest.raises(StaleFileError, match="no record"):
        _plan(1)


def test_a_stopped_run_with_a_call_log_of_other_settings_is_stale(
    data_in: Path,
) -> None:
    _write_first_stage_files()
    [run] = _plan(1)
    save_record(run.call_log, {"model": "m"})
    run.call_log.write_text("")

    with pytest.raises(StaleFileError, match="calls.jsonl"):
        _plan(1, _variant("other"))


def test_a_plan_writes_no_call_log(data_in: Path) -> None:
    _write_first_stage_files()

    [run] = _plan(1)

    assert list(run.path.parent.iterdir()) == []


def test_a_run_without_its_first_stage_asks_for_retrieve_not_a_delete(
    data_in: Path,
) -> None:
    _write_first_stage_files()
    [run] = _plan(1)
    _finish(run)
    paths.run_file(SUBSET, FIRST_STAGE_NAME).unlink()

    with pytest.raises(StaleFileError) as error:
        completed_runs(SUBSET, _variant())

    message = str(error.value)
    assert "needs its first stage" in message
    assert "`secondpass retrieve --subset development`" in message
    assert "Delete" not in message


def test_completed_runs_are_the_finished_runs_in_order(data_in: Path) -> None:
    _write_first_stage_files()
    first, _, third = _plan(3)
    _finish(third)
    _finish(first)

    assert completed_runs(SUBSET, _variant()) == [first, third]


def test_completed_runs_stop_on_a_stale_run(data_in: Path) -> None:
    _write_first_stage_files()
    [run] = _plan(1)
    _finish(run)

    with pytest.raises(StaleFileError, match="model was m, now other"):
        completed_runs(SUBSET, _variant("other"))


def test_a_variant_without_runs_has_no_completed_runs(data_in: Path) -> None:
    assert completed_runs(SUBSET, _variant()) == []


@pytest.mark.parametrize("name", ["run-1-abc", "pass-0001-" + "0" * 32])
def test_a_folder_with_an_invalid_run_name_stops(data_in: Path, name: str) -> None:
    (current_folder(SUBSET, NAME) / name).mkdir(parents=True)

    with pytest.raises(InvalidDataError, match="invalid Run name"):
        completed_runs(SUBSET, _variant())


def test_hidden_files_in_the_current_folder_are_ignored(data_in: Path) -> None:
    folder = current_folder(SUBSET, NAME)
    folder.mkdir(parents=True)
    (folder / ".DS_Store").write_text("")

    assert completed_runs(SUBSET, _variant()) == []


def test_the_first_stage_files_of_a_variant_must_both_exist(data_in: Path) -> None:
    variant = _variant()
    assert not has_first_stage_files(SUBSET, variant)

    write_run(paths.run_file(SUBSET, FIRST_STAGE_NAME), {}, tag=FIRST_STAGE_NAME)
    assert not has_first_stage_files(SUBSET, variant)

    write_document_texts(paths.document_texts_file(SUBSET, FIRST_STAGE_NAME), {})
    assert has_first_stage_files(SUBSET, variant)


def test_the_rerank_hint_names_the_subset_the_variant_and_the_runs() -> None:
    command = "secondpass rerank --subset development --variant " + NAME

    assert rerank_hint(SUBSET, _variant()) == f"`{command}`"
    assert rerank_hint(SUBSET, _variant(), 3) == f"`{command} --runs 3`"
