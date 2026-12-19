"""Find the current Runs of a Variant and keep each Run's files together."""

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
from secondpass.record import StaleFileError

if TYPE_CHECKING:
    from secondpass.variants import VariantName


_PASS_NAME = re.compile(r"pass-([0-9]+)-[0-9a-f]{32}")


@dataclass(frozen=True)
class VariantRun:
    """One execution of a Variant, identified by its Run file."""

    variant: VariantName
    path: Path
    pass_number: int | None = None

    @property
    def id(self) -> str:
        """The name of this Run in evaluation and reporting."""
        return self.path.stem

    @property
    def label(self) -> str:
        """A readable Run name for tables."""
        if self.pass_number is None:
            return self.id
        return f"{self.variant} / pass {self.pass_number}"

    @property
    def call_log(self) -> Path:
        """The Call log next to the Run file."""
        return paths.call_log_for(self.path)

    @property
    def measurements(self) -> Path:
        """The measurements next to the Call log."""
        return paths.variant_measurements_for(self.path)


def legacy_run(subset: str, variant: VariantName) -> VariantRun:
    """The Run used by the original single-pass command."""
    return VariantRun(variant, paths.run_file(subset, variant))


def current_folder(subset: str, variant: VariantName) -> Path:
    """The folder that holds the current set of passes of a Variant."""
    return paths.runs_dir(subset) / variant / "current"


def _uses_passes(subset: str, variant: VariantName) -> bool:
    folder = current_folder(subset, variant)
    for path in (folder.parent, folder):
        if path.exists() and not path.is_dir():
            raise InvalidDataError(f"{path} must be a directory.")
    return folder.parent.is_dir()


def current_passes(subset: str, variant: VariantName) -> dict[int, VariantRun]:
    """The allocated passes by number, including ones that have yet to finish."""
    passes = {}
    for folder in current_folder(subset, variant).glob("pass-*"):
        match = _PASS_NAME.fullmatch(folder.name)
        if match is None or not folder.is_dir():
            raise InvalidDataError(
                f"{folder} has an invalid pass name or is not a folder."
            )
        number = int(match[1])
        if number < 1 or number in passes:
            raise InvalidDataError(f"{folder} has a duplicate or invalid pass number.")
        passes[number] = VariantRun(variant, folder / f"{folder.name}.run", number)
    return dict(sorted(passes.items()))


def add_passes(
    subset: str, variant: VariantName, existing: list[VariantRun], count: int
) -> list[VariantRun]:
    """Fill missing pass numbers before making Calls so each Run keeps its ID."""
    folder = current_folder(subset, variant)
    passes = {run.pass_number: run for run in existing if run.pass_number is not None}
    if max(passes, default=0) > count:
        raise StaleFileError(
            f"{folder} already has a pass numbered above {count}. Move the "
            f"folder out of the Run folder to start a new set of {count}."
        )
    for number in range(1, count + 1):
        if number not in passes:
            run_id = f"pass-{number:04d}-{uuid4().hex}"
            pass_folder = folder / run_id
            pass_folder.mkdir(parents=True)
            passes[number] = VariantRun(variant, pass_folder / f"{run_id}.run", number)
    return [passes[number] for number in range(1, count + 1)]


def runs_to_resume(
    subset: str, variant: VariantName, passes: int | None
) -> tuple[list[VariantRun], int | None]:
    """Select existing Runs and the size of the current set, if applicable."""
    grouped = _uses_passes(subset, variant)
    if not grouped and passes is None:
        legacy = legacy_run(subset, variant)
        if legacy.path.is_file() or legacy.call_log.is_file():
            return [legacy], None
    existing = current_passes(subset, variant)
    count = passes if passes is not None else max(existing, default=1)
    return list(existing.values()), count


def completed_runs(subset: str, variant: VariantName) -> list[VariantRun]:
    """Find completed Runs in the current set or the older single Run."""
    if _uses_passes(subset, variant):
        runs = current_passes(subset, variant).values()
        return [run for run in runs if run.path.is_file()]
    legacy = legacy_run(subset, variant)
    return [legacy] if legacy.path.is_file() else []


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
