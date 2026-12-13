"""The First stage: one interface for every source of BM25 Candidates.

`write_first_stages` writes each Run together with the text of its Candidates
and its measurements, so that they cannot get out of step. The run file is
written last: if it exists, the other outputs of that Run were written too.
An existing Run is kept only if its record matches (see `record.py`) and its
passage file exists.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Self

from secondpass import paths
from secondpass.passages import write_passages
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

    def record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        """The settings and inputs that `retrieve` makes a Run from."""
        ...

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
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
    candidate_count: int,
    fetch_passages: Callable[[set[str]], Mapping[str, str]],
) -> tuple[dict[str, Run], list[str]]:
    """Return the Run of each stage, after making the ones that are not complete.

    A Run is complete if its run file and its passage file exist. The second
    value names the stages whose Run was complete and was kept. A stale run file
    stops the command.
    `fetch_passages` reads the whole collection, so it is called at most once,
    for all the new Runs together.
    """
    records = {stage.name: stage.record(queries, candidate_count) for stage in stages}
    kept_runs = _read_complete_runs(subset, records)
    stages_to_run = [stage for stage in stages if stage.name not in kept_runs]
    new_runs = {
        stage.name: _retrieve_for_every_query(stage, queries, candidate_count)
        for stage in stages_to_run
    }
    _write_passage_files(subset, new_runs, fetch_passages)
    for stage in stages_to_run:
        _write_run_file_and_its_facts(
            subset, stage, new_runs[stage.name], records[stage.name]
        )
    all_runs = kept_runs | new_runs
    # The tables list the Runs in the order of the stages, kept or new.
    return {stage.name: all_runs[stage.name] for stage in stages}, list(kept_runs)


def _read_complete_runs(
    subset: str, records: Mapping[str, Mapping[str, object]]
) -> dict[str, Run]:
    """Read each complete Run, after checking every existing run file.

    The check comes before any slow work, so that a stale file stops early.
    """
    command = command_hint("retrieve", subset)
    complete_runs: dict[str, Run] = {}
    for name, record in records.items():
        run_path = paths.run_file(subset, name)
        if not run_path.exists():
            continue
        check_record(run_path, record, path_to_delete=run_path, command=command)
        if paths.passages_file(subset, name).exists():
            complete_runs[name] = read_run(run_path)
    return complete_runs


def _retrieve_for_every_query(
    stage: FirstStage, queries: Mapping[str, str], candidate_count: int
) -> Run:
    """The Run of one stage, or an error if a Query has no Candidates."""
    run = stage.retrieve(queries, candidate_count)
    queries_without_candidates = sorted(queries.keys() - run.keys())
    if queries_without_candidates:
        raise FirstStageError(
            f"{stage.name} has no Candidates for {queries_without_candidates}."
        )
    return run


def _write_passage_files(
    subset: str,
    runs: Mapping[str, Run],
    fetch_passages: Callable[[set[str]], Mapping[str, str]],
) -> None:
    """Write the passage file of each Run, from one pass over the collection."""
    if not runs:
        return
    doc_ids_by_run = {
        name: {
            candidate.doc_id for candidates in run.values() for candidate in candidates
        }
        for name, run in runs.items()
    }
    all_doc_ids = set().union(*doc_ids_by_run.values())
    texts = fetch_passages(all_doc_ids)
    doc_ids_without_text = sorted(all_doc_ids - texts.keys())
    if doc_ids_without_text:
        raise FirstStageError(f"Not in the collection: {doc_ids_without_text[:5]}")
    for name, doc_ids in doc_ids_by_run.items():
        write_passages(
            paths.passages_file(subset, name),
            {doc_id: texts[doc_id] for doc_id in doc_ids},
        )


def _write_run_file_and_its_facts(
    subset: str, stage: FirstStage, run: Run, record: Mapping[str, object]
) -> None:
    """Write the measurements and the record of a Run, and then its run file.

    The run file is last: if it exists, the other files were written.
    """
    measured = stage.measurements()
    if measured is not None:
        measured.save(paths.measurements_file(subset, stage.name))
    path = paths.run_file(subset, stage.name)
    save_record(path, record)
    write_run(path, run, tag=stage.name)
