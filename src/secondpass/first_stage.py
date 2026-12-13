"""The First stage: one interface for every source of BM25 Candidates.

`write_first_stages` writes each Run together with the text of its Candidates
and its measurements, so that they cannot get out of step. The run file is
written last: if it exists, the other outputs of that Run were written too.
An existing Run is kept only if its record matches (see `record.py`).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Self

from secondpass import paths
from secondpass.passages import read_passages, write_passages
from secondpass.record import check_record, checksum, command_hint, save_record
from secondpass.runs import Run, read_run, write_run

# The names of the two adapters and of their Runs.
LOCAL_RUN = "local-bm25-pyterrier"
PUBLISHED_RUN = "published-bm25-pyserini"


@dataclass(frozen=True)
class Measurements:
    """What it cost to build the index of a First stage."""

    indexing_seconds: float
    # The macOS "peak memory footprint" of the process that built the index.
    peak_memory_bytes: int

    def save(self, path: Path) -> None:
        """Write the values as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self | None:
        """Read what `save` wrote, or None if there is no file."""
        return cls(**json.loads(path.read_text())) if path.exists() else None


class FirstStage(Protocol):
    """An adapter that connects the First stage to one technology or data source."""

    @property
    def name(self) -> str:
        """The name of the adapter and of its Run."""
        ...

    def record(self, queries: Mapping[str, str], k: int) -> dict[str, object]:
        """The settings and inputs that `retrieve` makes a Run from."""
        ...

    def retrieve(self, queries: Mapping[str, str], k: int) -> Run:
        """The best k Candidates of each Query."""
        ...

    def measurements(self) -> Measurements | None:
        """The measurements of the index behind `retrieve`, if it has one."""
        ...


class FirstStageError(ValueError):
    """A First stage cannot give a complete Run."""


def queries_checksum(queries: Mapping[str, str]) -> str:
    """The checksum of the IDs and texts of some Queries."""
    return checksum(json.dumps(sorted(queries.items())).encode())


def read_measurements(subset: str, name: str) -> Measurements | None:
    """The measurements that were written with a Run, if there are any."""
    return Measurements.load(paths.measurements_file(subset, name))


def write_first_stages(
    stages: Sequence[FirstStage],
    subset: str,
    queries: Mapping[str, str],
    k: int,
    fetch_passages: Callable[[set[str]], Mapping[str, str]],
) -> tuple[dict[str, Run], list[str]]:
    """Return the Run of each stage, after writing what is missing on disk.

    The second value names the stages whose run file existed and was kept. A
    stale run file stops the command.
    `fetch_passages` reads the whole collection, so it is called at most once,
    for all the Runs together.
    """
    records = {stage.name: stage.record(queries, k) for stage in stages}
    # Check every kept Run first, so that a stale one stops before slow work.
    runs: dict[str, Run] = {}
    for stage in stages:
        path = paths.run_file(subset, stage.name)
        if path.exists():
            command = command_hint("retrieve", subset)
            check_record(path, records[stage.name], delete=path, command=command)
            runs[stage.name] = read_run(path)
    kept = list(runs)

    new = [stage for stage in stages if stage.name not in runs]
    for stage in new:
        run = stage.retrieve(queries, k)
        missing = sorted(queries.keys() - run.keys())
        if missing:
            raise FirstStageError(f"{stage.name} has no Candidates for {missing}.")
        runs[stage.name] = run
    # The tables list the Runs in the order of the stages, kept or new.
    runs = {stage.name: runs[stage.name] for stage in stages}

    stale: dict[str, set[str]] = {}
    for name, run in runs.items():
        wanted = {c.doc_id for candidates in run.values() for c in candidates}
        path = paths.passages_file(subset, name)
        if not path.exists() or not wanted <= read_passages(path).keys():
            stale[name] = wanted
    if stale:
        wanted = set().union(*stale.values())
        texts = fetch_passages(wanted)
        absent = sorted(wanted - texts.keys())
        if absent:
            raise FirstStageError(f"Not in the collection: {absent[:5]}")
        for name, doc_ids in stale.items():
            write_passages(
                paths.passages_file(subset, name), {d: texts[d] for d in doc_ids}
            )

    for stage in new:
        measured = stage.measurements()
        if measured is not None:
            measured.save(paths.measurements_file(subset, stage.name))
        path = paths.run_file(subset, stage.name)
        save_record(path, records[stage.name])
        write_run(path, runs[stage.name], tag=stage.name)
    return runs, kept
