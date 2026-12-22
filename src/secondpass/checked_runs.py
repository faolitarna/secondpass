"""The Runs of a subset that a command can trust.

`read_checked_runs` checks the First stage Runs and the completed Variant Runs of a
subset before it reads one, and stops on a stale or unknown one
(docs/adr/0002-stop-on-stale-files.md). It also checks that each Variant Run has
the Candidates of our BM25, because a Reranker only changes their order.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from secondpass.first_stage.retrieve import (
    LOCAL_RUN_NAME,
    FirstStage,
    check_first_stage_run,
)
from secondpass.shared import paths
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError
from secondpass.shared.runs import Run, read_run
from secondpass.variants.catalog import VARIANTS
from secondpass.variants.runs import VariantRun, completed_runs

# See docs/reranker-comparison-design-and-predictions.md,
# section "Pipeline": each Reranker reorders the top 100 Candidates.
CANDIDATE_COUNT = 100


@dataclass(frozen=True)
class CheckedRuns:
    """The Runs of one subset, by Run name, after every check.

    `runs` has the First stage Runs first, and then the Variant Runs.
    `variant_runs` has the files and the Run number of each Variant Run.
    """

    runs: dict[str, Run]
    variant_runs: dict[str, VariantRun]


def _no_documents() -> Iterator[tuple[str, str]]:
    """A check of a Run only builds its record, so it never reads the documents."""
    raise RuntimeError("A check of a Run does not read the documents.")


def first_stages(
    read_documents: Callable[[], Iterator[tuple[str, str]]] = _no_documents,
) -> list[FirstStage]:
    """The adapters of the First stage, in table order.

    `read_documents` gives each document ID and text. It is read only to build the
    index of our BM25, so a check of a Run does not need it.
    """
    from secondpass.first_stage.local_bm25 import LocalBm25
    from secondpass.first_stage.published_run import PublishedBm25

    return [LocalBm25(paths.index_dir(), read_documents), PublishedBm25()]


def check_first_stage(
    subset: str, name: str, queries: Mapping[str, str], stages: Sequence[FirstStage]
) -> None:
    """Raise `StaleFileError` if the Run `name` is stale or no stage writes it."""
    for stage in stages:
        if stage.name == name:
            check_first_stage_run(stage, subset, queries, CANDIDATE_COUNT)
            return
    raise StaleFileError(
        f"{paths.run_file(subset, name)} is not a Run that this program knows. "
        "Move it out of the folder."
    )


def read_checked_runs(
    subset: str, queries: Mapping[str, str], stages: Sequence[FirstStage]
) -> CheckedRuns:
    """Check and read the First stage Runs and the completed Variant Runs.

    A subset without Run files gives no Runs. Raise `StaleFileError` for a stale or
    unknown Run file. Raise `InvalidDataError` for a malformed Run file, or for a
    Variant Run whose Candidates differ from those of our BM25.
    """
    variant_runs = {
        run.id: run
        for name in sorted(VARIANTS)
        for run in completed_runs(subset, VARIANTS[name])
    }
    first_stage_names = _first_stage_run_names(subset, stages)
    for name in first_stage_names:
        check_first_stage(subset, name, queries, stages)
    runs = {name: read_run(paths.run_file(subset, name)) for name in first_stage_names}
    for name, variant_run in variant_runs.items():
        runs[name] = read_run(variant_run.path)
        _check_candidates(name, runs[name], runs[LOCAL_RUN_NAME], queries)
    return CheckedRuns(runs, variant_runs)


def _first_stage_run_names(subset: str, stages: Sequence[FirstStage]) -> list[str]:
    """The names of the Runs outside the Variant folders, known ones first."""
    existing = sorted(path.stem for path in paths.runs_dir(subset).glob("*.run"))
    known = [stage.name for stage in stages if stage.name in existing]
    return known + [name for name in existing if name not in known]


def _check_candidates(
    name: str, run: Run, local_run: Run, queries: Mapping[str, str]
) -> None:
    """Raise `InvalidDataError` if a Query has other Candidates than in `local_run`."""
    for query_id in queries:
        expected = sorted(candidate.doc_id for candidate in local_run.get(query_id, []))
        actual = sorted(candidate.doc_id for candidate in run.get(query_id, []))
        if actual != expected:
            raise InvalidDataError(
                f"Run {name}, Query {query_id}: Candidates differ from local BM25."
            )
