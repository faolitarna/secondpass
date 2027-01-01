from pathlib import Path

import pytest

from secondpass.checked_runs import CANDIDATE_COUNT, first_stages
from secondpass.first_stage.retrieve import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME
from secondpass.report.data import RunLabel, run_label
from secondpass.report.evaluate import NDCG
from secondpass.shared import paths, trec_dl
from secondpass.shared.document_texts import write_document_texts
from secondpass.shared.files import InvalidDataError
from secondpass.shared.record import StaleFileError, save_record
from secondpass.shared.runs import Run, ScoredCandidate, write_run
from secondpass.subset_evaluation import evaluate_subset
from secondpass.variants.call_log import Attempt, Usage, append_attempt
from secondpass.variants.catalog import VARIANTS, VariantName
from secondpass.variants.runs import VariantRun, plan_runs, variant_record

SUBSET = "development"
QUERIES = {"q1": "first query", "q2": "second query"}


@pytest.fixture(autouse=True)
def grades(data_in: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One relevant Document for each Query."""
    monkeypatch.setattr(
        trec_dl, "qrels", lambda: [(query_id, "relevant", 3) for query_id in QUERIES]
    )


def _run(*doc_ids: str) -> Run:
    return {
        query_id: [
            ScoredCandidate(doc_id, float(-position))
            for position, doc_id in enumerate(doc_ids)
        ]
        for query_id in QUERIES
    }


def _write_first_stage_runs() -> None:
    """Both First stage Runs. The relevant Document is second."""
    run = _run("other", "relevant")
    for stage in first_stages():
        path = paths.run_file(SUBSET, stage.name)
        save_record(path, stage.run_record(QUERIES, CANDIDATE_COUNT))
        write_run(path, run, tag=stage.name)
        write_document_texts(
            paths.document_texts_file(SUBSET, stage.name),
            {"other": "a text", "relevant": "a text"},
        )


def _write_variant_run() -> VariantRun:
    """A Variant Run that puts the relevant Document first, at $0.01 for each Query."""
    variant = VARIANTS[VariantName.openrouter_cohere]
    run = plan_runs(SUBSET, variant, run_count=1)[0].run
    record = variant_record(SUBSET, variant)
    save_record(run.path, record)
    write_run(run.path, _run("relevant", "other"), tag=variant.name)
    for query_id in QUERIES:
        append_attempt(
            run.call_log, Attempt(query_id, 1.0, "ok", Usage(0.01), {}, None)
        )
    return run


def test_a_variant_run_keeps_its_label_its_scores_and_its_cost() -> None:
    _write_first_stage_runs()
    run = _write_variant_run()

    data = evaluate_subset(SUBSET, QUERIES)

    assert data.evaluation.run_names == [LOCAL_RUN_NAME, PUBLISHED_RUN_NAME, run.id]
    assert run_label(data.evaluation, run.id) == RunLabel(
        VariantName.openrouter_cohere, 1
    )
    assert data.evaluation.mean(run.id, NDCG) == 1.0
    assert data.costs == {run.id: pytest.approx(0.02)}
    assert data.runs[run.id] == _run("relevant", "other")


def test_a_subset_without_runs_asks_for_retrieve() -> None:
    with pytest.raises(StaleFileError, match="secondpass retrieve --subset"):
        evaluate_subset(SUBSET, QUERIES)


def test_a_run_that_lost_a_query_is_invalid_and_named() -> None:
    _write_first_stage_runs()
    path = paths.run_file(SUBSET, PUBLISHED_RUN_NAME)
    write_run(path, {"q1": _run("relevant")["q1"]}, tag=PUBLISHED_RUN_NAME)

    with pytest.raises(InvalidDataError, match=rf"{PUBLISHED_RUN_NAME} .*q2"):
        evaluate_subset(SUBSET, QUERIES)


def test_a_damaged_call_log_is_named_with_its_line() -> None:
    _write_first_stage_runs()
    run = _write_variant_run()
    run.call_log.write_text("{")

    with pytest.raises(InvalidDataError, match=rf"{run.call_log.name}, line 1"):
        evaluate_subset(SUBSET, QUERIES)
