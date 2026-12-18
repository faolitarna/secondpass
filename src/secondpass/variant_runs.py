"""Find the current Runs of a Variant and keep each Run's files together."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from secondpass import paths
from secondpass.record import StaleFileError

if TYPE_CHECKING:
    from secondpass.variants import VariantName


@dataclass(frozen=True)
class VariantRun:
    """One execution of a Variant, identified by its Run file."""

    variant: VariantName
    path: Path

    @property
    def id(self) -> str:
        """The name of this Run in evaluation and reporting."""
        return self.path.stem

    @property
    def label(self) -> str:
        """A readable Run name for tables."""
        if self.id == self.variant:
            return self.id
        number = self.id.split("-", maxsplit=2)[1].lstrip("0")
        return f"{self.variant} / pass {number}"

    @property
    def call_log(self) -> Path:
        """The Call log next to the Run file."""
        return self.path.with_suffix(".calls.jsonl")

    @property
    def measurements(self) -> Path:
        """The measurements next to the Call log."""
        return self.path.with_suffix(".measurements.json")


def legacy_run(subset: str, variant: VariantName) -> VariantRun:
    """The Run used by the original single-pass command."""
    return VariantRun(variant, paths.run_file(subset, variant))


def current_folder(subset: str, variant: VariantName) -> Path:
    """The folder that holds the current set of passes of a Variant."""
    return paths.runs_dir(subset) / variant


def current_passes(subset: str, variant: VariantName) -> list[VariantRun]:
    """The allocated passes in order, including ones that have yet to finish."""
    return [
        VariantRun(variant, folder / f"{folder.name}.run")
        for folder in sorted(current_folder(subset, variant).glob("pass-*"))
        if folder.is_dir()
    ]


def add_passes(
    subset: str, variant: VariantName, passes: list[VariantRun], count: int
) -> list[VariantRun]:
    """Allocate IDs before making Calls so an interrupted pass keeps its ID."""
    folder = current_folder(subset, variant)
    if len(passes) > count:
        raise StaleFileError(
            f"{folder} has {len(passes)} passes. Move it out of the Run folder "
            f"to start a new set of {count}."
        )
    new_passes = []
    for number in range(len(passes) + 1, count + 1):
        run_id = f"pass-{number:04d}-{uuid4().hex}"
        pass_folder = folder / run_id
        pass_folder.mkdir(parents=True)
        new_passes.append(VariantRun(variant, pass_folder / f"{run_id}.run"))
    return passes + new_passes


def completed_runs(subset: str, variant: VariantName) -> list[VariantRun]:
    """Find completed Runs in the current set or the older single Run."""
    passes = current_passes(subset, variant)
    if not current_folder(subset, variant).is_dir():
        passes = [legacy_run(subset, variant)]
    return [run for run in passes if run.path.is_file()]
