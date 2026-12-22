"""The First stage: one interface for every source of BM25 Candidates.

`write_first_stage_runs` writes each Run together with the text of its Candidates
and its measurements, so that they cannot get out of step. The run file is
written last: if it exists, the other outputs of that Run were written too.
An existing Run is kept only if its record matches (see `shared/record.py`) and its
document text file exists.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Self

from secondpass.shared import paths
from secondpass.shared.document_texts import write_document_texts
from secondpass.shared.files import check_duration, read_json_object, replace_file
from secondpass.shared.record import check_record, checksum, command_hint, save_record
from secondpass.shared.runs import Run, read_run, write_run

# The names of the two adapters and of their Runs.
LOCAL_RUN_NAME = "local-bm25-pyterrier"
PUBLISHED_RUN_NAME = "published-bm25-pyserini"
# The First stage Runs come first in every table, ours before the Published run.
FIRST_STAGE_RUN_NAMES = (LOCAL_RUN_NAME, PUBLISHED_RUN_NAME)


@dataclass(frozen=True)
class Measurements:
    """What it cost to build the index of a First stage."""

    indexing_seconds: float
    # The macOS "peak memory footprint" of the process that built the index.
    peak_memory_bytes: int

    def save(self, path: Path) -> None:
        """Write the values as JSON."""
        replace_file(path, json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self | None:
        """Read what `save` wrote, or None if there is no file."""
        if not path.exists():
            return None
        return read_json_object(path, cls._from_json)

    @classmethod
    def _from_json(cls, values: dict[str, Any]) -> Self:
        measurements = cls(**values)
        check_duration("indexing_seconds", measurements.indexing_seconds)
        # `type`, because `isinstance` also accepts True as an int.
        peak_memory = measurements.peak_memory_bytes
        if type(peak_memory) is not int or peak_memory <= 0:
            raise ValueError("peak_memory_bytes must be a whole number above zero.")
        return measurements


class FirstStage(Protocol):
    """An adapter that connects the First stage to one technology or data source."""

    @property
    def name(self) -> str:
        """The name of the adapter and of its Run."""
        ...

    def run_record(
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


def check_first_stage_run(
    stage: FirstStage, subset: str, queries: Mapping[str, str], candidate_count: int
) -> None:
    """Raise `StaleFileError` if the existing Run of `stage` is stale.

    The message names the `retrieve` command that makes the Run again.
    """
    _check_run_file(subset, stage.name, stage.run_record(queries, candidate_count))


def _check_run_file(subset: str, name: str, record: Mapping[str, object]) -> None:
    """Raise `StaleFileError` if the run file of a Run was not made with `record`."""
    run_path = paths.run_file(subset, name)
    check_record(
        run_path,
        record,
        path_to_delete=run_path,
        command=command_hint("retrieve", subset),
    )


def write_first_stage_runs(
    stages: Sequence[FirstStage],
    subset: str,
    queries: Mapping[str, str],
    candidate_count: int,
    fetch_document_texts: Callable[[set[str]], Mapping[str, str]],
) -> tuple[dict[str, Run], list[str]]:
    """Return the Run of each stage, after making the ones that are not complete.

    A Run is complete if its run file and its document text file exist. The second
    value names the stages whose Run was complete and was kept. A stale run file
    stops the command.
    `fetch_document_texts` reads the whole collection, so it is called at most once,
    for all the new Runs together.
    """
    records = {
        stage.name: stage.run_record(queries, candidate_count) for stage in stages
    }
    kept_runs = _read_complete_runs(subset, records)
    stages_to_run = [stage for stage in stages if stage.name not in kept_runs]
    new_runs = {
        stage.name: _retrieve_for_every_query(stage, queries, candidate_count)
        for stage in stages_to_run
    }
    _write_document_text_files(subset, new_runs, fetch_document_texts)
    for stage in stages_to_run:
        _write_run_with_record_and_measurements(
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
    complete_runs: dict[str, Run] = {}
    for name, record in records.items():
        run_path = paths.run_file(subset, name)
        if not run_path.exists():
            continue
        _check_run_file(subset, name, record)
        if paths.document_texts_file(subset, name).exists():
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


def _write_document_text_files(
    subset: str,
    runs: Mapping[str, Run],
    fetch_document_texts: Callable[[set[str]], Mapping[str, str]],
) -> None:
    """Write the document text file of each Run, from one pass over the collection."""
    if not runs:
        return
    doc_ids_by_run = {
        name: {
            candidate.doc_id for candidates in run.values() for candidate in candidates
        }
        for name, run in runs.items()
    }
    all_doc_ids = set().union(*doc_ids_by_run.values())
    texts = fetch_document_texts(all_doc_ids)
    doc_ids_without_text = sorted(all_doc_ids - texts.keys())
    if doc_ids_without_text:
        raise FirstStageError(f"Not in the collection: {doc_ids_without_text[:5]}")
    for name, doc_ids in doc_ids_by_run.items():
        write_document_texts(
            paths.document_texts_file(subset, name),
            {doc_id: texts[doc_id] for doc_id in doc_ids},
        )


def _write_run_with_record_and_measurements(
    subset: str, stage: FirstStage, run: Run, record: Mapping[str, object]
) -> None:
    """Write the measurements and the record of a Run, and then its run file.

    The run file is last: if it exists, the other files were written.
    """
    measurements = stage.measurements()
    if measurements is not None:
        measurements.save(paths.measurements_file(subset, stage.name))
    path = paths.run_file(subset, stage.name)
    save_record(path, record)
    write_run(path, run, tag=stage.name)
