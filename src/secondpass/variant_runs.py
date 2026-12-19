"""Plan and find the Runs of a Variant, and keep the files of each Run together.

The Runs of a Variant on one subset are in its `current` folder, one folder for
each Run: `run-0001-<id>/run-0001-<id>.run`, next to its Call log and its
measurements. `plan_runs` tells `rerank` which Runs to make, and
`completed_runs` tells `evaluate` which Runs to score. Both check each file
before any slow work and stop on a stale one
(docs/adr/0002-stop-on-stale-files.md).
"""

from __future__ import annotations

import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from filelock import FileLock, Timeout

from secondpass import paths
from secondpass.files import InvalidDataError
from secondpass.record import StaleFileError, check_record, command_hint

if TYPE_CHECKING:
    from secondpass.variants import Variant, VariantName


_RUN_NAME = re.compile(r"run-([0-9]+)-[0-9a-f]{32}")


@dataclass(frozen=True)
class VariantRun:
    """One Run of a Variant, identified by its Run file."""

    variant: VariantName
    path: Path
    run_number: int

    @property
    def id(self) -> str:
        """The name of this Run in evaluation and reporting."""
        return self.path.stem

    @property
    def call_log(self) -> Path:
        """The Call log next to the Run file."""
        return paths.call_log_for(self.path)

    @property
    def measurements(self) -> Path:
        """The measurements next to the Call log."""
        return paths.variant_measurements_for(self.path)


@dataclass(frozen=True)
class PlannedRun:
    """A Run that `rerank` skips when it is completed, and makes otherwise."""

    run: VariantRun
    completed: bool


def rerank_hint(subset: str, variant: Variant, run_count: int | None = None) -> str:
    """The command that makes the Runs of a Variant."""
    runs_option = "" if run_count is None else f" --runs {run_count}"
    command = f"secondpass rerank --subset {subset} --variant {variant.name}"
    return f"`{command}{runs_option}`"


def first_stage_files(subset: str, variant: Variant) -> tuple[Path, Path]:
    """The First stage Run of a Variant and the text of its Candidates."""
    return (
        paths.run_file(subset, variant.first_stage),
        paths.document_texts_file(subset, variant.first_stage),
    )


def has_first_stage_files(subset: str, variant: Variant) -> bool:
    """Whether the First stage Run of a Variant and its document texts exist."""
    return all(path.exists() for path in first_stage_files(subset, variant))


def variant_record(subset: str, variant: Variant) -> dict[str, object]:
    """The record of the settings and inputs that make a Run of `variant`."""
    return variant.record(*first_stage_files(subset, variant))


def check_call_log(run: VariantRun, record: dict[str, object], command: str) -> None:
    """Raise `StaleFileError` if the Call log of a stopped Run has other settings."""
    if run.call_log.exists():
        check_record(run.call_log, record, path_to_delete=run.call_log, command=command)


def current_folder(subset: str, variant: VariantName) -> Path:
    """The folder that holds the current Runs of a Variant."""
    return paths.runs_dir(subset) / variant / "current"


def plan_runs(subset: str, variant: Variant, run_count: int | None) -> list[PlannedRun]:
    """The Runs of the current set in order, after a check of every existing file.

    Without `run_count`, the set keeps the Runs that exist, or gets one Run. A
    missing Run number gets a new folder, so that each Run keeps its ID. Raise
    `StaleFileError` for a stale file or for a Run numbered above `run_count`.
    """
    existing = _current_runs(subset, variant.name)
    count = run_count if run_count is not None else max(existing, default=1)
    if max(existing, default=0) > count:
        raise StaleFileError(
            f"{current_folder(subset, variant.name)} already has a Run numbered "
            f"above {count}. Move the folder out of the Run folder to start a new "
            f"set of {count}."
        )
    hint = rerank_hint(subset, variant, run_count)
    completed = {
        number: _is_completed(subset, variant, run, hint)
        for number, run in existing.items()
    }
    runs = existing | {
        number: _new_run(subset, variant.name, number)
        for number in range(1, count + 1)
        if number not in existing
    }
    return [
        PlannedRun(runs[number], completed.get(number, False))
        for number in range(1, count + 1)
    ]


def completed_runs(subset: str, variant: Variant) -> list[VariantRun]:
    """The finished Runs of the current set in order, after a check of each one."""
    runs = [
        run
        for run in _current_runs(subset, variant.name).values()
        if run.path.is_file()
    ]
    for run in runs:
        _check_finished_run(subset, variant, run, rerank_hint(subset, variant))
    return runs


def _is_completed(subset: str, variant: Variant, run: VariantRun, hint: str) -> bool:
    if run.path.exists():
        _check_finished_run(subset, variant, run, hint)
        return True
    check_call_log(run, variant_record(subset, variant), hint)
    return False


def _check_finished_run(
    subset: str, variant: Variant, run: VariantRun, hint: str
) -> None:
    # A Run whose First stage files are missing is not stale, so the message asks
    # for `retrieve` and does not ask to delete the Run.
    if not has_first_stage_files(subset, variant):
        raise StaleFileError(
            f"{run.path} needs its first stage. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    check_record(
        run.path,
        variant_record(subset, variant),
        path_to_delete=run.path,
        command=hint,
    )


def _new_run(subset: str, variant: VariantName, number: int) -> VariantRun:
    run_id = f"run-{number:04d}-{uuid4().hex}"
    folder = current_folder(subset, variant) / run_id
    folder.mkdir(parents=True)
    return VariantRun(variant, folder / f"{run_id}.run", number)


def _current_runs(subset: str, variant: VariantName) -> dict[int, VariantRun]:
    _check_layout(subset, variant)
    runs: dict[int, VariantRun] = {}
    folder = current_folder(subset, variant)
    entries = sorted(folder.iterdir()) if folder.is_dir() else []
    for run_folder in entries:
        # The system can put hidden files, such as `.DS_Store`, in any folder.
        if run_folder.name.startswith("."):
            continue
        run = _read_run_folder(variant, run_folder)
        if run.run_number in runs:
            raise InvalidDataError(f"{run_folder} has a duplicate Run number.")
        runs[run.run_number] = run
    return dict(sorted(runs.items()))


def _check_layout(subset: str, variant: VariantName) -> None:
    _refuse_old_layout(subset, variant)
    folder = current_folder(subset, variant)
    for path in (folder.parent, folder):
        if path.exists() and not path.is_dir():
            raise InvalidDataError(f"{path} must be a directory.")


def _read_run_folder(variant: VariantName, run_folder: Path) -> VariantRun:
    match = _RUN_NAME.fullmatch(run_folder.name)
    if match is None or not run_folder.is_dir():
        raise InvalidDataError(
            f"{run_folder} has an invalid Run name or is not a folder. "
            "A Run folder is named run-NNNN-<id>."
        )
    number = int(match[1])
    if number < 1:
        raise InvalidDataError(f"{run_folder} has an invalid Run number.")
    return VariantRun(variant, run_folder / f"{run_folder.name}.run", number)


def _refuse_old_layout(subset: str, variant: VariantName) -> None:
    run_path = paths.run_file(subset, variant)
    for old_file in (run_path, paths.call_log_for(run_path)):
        if old_file.exists():
            raise StaleFileError(
                f"{old_file} is from the old single-Run layout. "
                f"Move it out of {paths.runs_dir(subset)}."
            )


@contextmanager
def lock_variant(subset: str, variant: VariantName) -> Generator[None]:
    """Give one rerank command access to this Variant's Run files at a time."""
    lock = FileLock(paths.runs_dir(subset) / f".{variant}.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout as err:
        raise InvalidDataError(f"{variant} is already running on {subset}.") from err
    try:
        yield
    finally:
        lock.release()
