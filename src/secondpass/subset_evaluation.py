"""From the saved Runs of a Subset to the data of its report."""

from collections.abc import Mapping

from secondpass.checked_runs import first_stages, read_checked_runs
from secondpass.report.data import ReportData, read_report_data
from secondpass.report.evaluate import RunDetails, evaluate
from secondpass.shared import paths, trec_dl
from secondpass.shared.record import StaleFileError, command_hint


def evaluate_subset(subset: str, queries: Mapping[str, str]) -> ReportData:
    """Check, read and score every Run of a Subset. Write no file.

    Raise `StaleFileError` if a Run is stale or if there is none. Raise
    `InvalidDataError` if a file is malformed or if a Run misses a Query.
    """
    checked = read_checked_runs(subset, queries, first_stages())
    if not checked.runs:
        raise StaleFileError(
            f"No run files in {paths.runs_dir(subset)}. "
            f"Run {command_hint('retrieve', subset)} first."
        )
    evaluation = evaluate(
        checked.runs,
        trec_dl.qrels(),
        subset,
        list(queries),
        run_details={
            name: RunDetails(run.variant, run.run_number)
            for name, run in checked.variant_runs.items()
        },
    )
    return read_report_data(evaluation, checked.variant_runs, rankings=checked.runs)
