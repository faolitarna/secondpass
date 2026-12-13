from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from typer.testing import CliRunner

from secondpass import local_bm25, paths, published_run, trec_dl
from secondpass.cli import app
from secondpass.document_texts import read_document_texts
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME, Measurements
from secondpass.runs import Run, ScoredCandidate, read_run, write_run
from secondpass.subset import read_subset

runner = CliRunner()
DEVELOPMENT_SUBSET_FILE = paths.subset_file("development")


@pytest.mark.parametrize(
    ("command", "help_text"),
    [
        ("retrieve", "Run the first stage"),
        ("rerank", "Reorder the candidates"),
        ("evaluate", "Score each run"),
        ("report", "Write the HTML report"),
    ],
)
def test_help_lists_each_step_with_its_help_text(command: str, help_text: str) -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert command in result.output
    assert help_text in result.output


def _development_query_ids() -> list[str]:
    return read_subset(DEVELOPMENT_SUBSET_FILE)


class FakeLocalBm25:
    """Stands in for the PyTerrier adapter. It puts the relevant Document second."""

    name = LOCAL_RUN_NAME

    def __init__(self, index_dir: Path, documents: object) -> None:
        pass

    def run_record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        return local_bm25.run_record(queries, candidate_count)

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
        return {
            query_id: [ScoredCandidate("other", 2.0), ScoredCandidate("relevant", 1.0)]
            for query_id in queries
        }

    def measurements(self) -> Measurements:
        return Measurements(indexing_seconds=423.0, peak_memory_bytes=3_900_000_000)


@pytest.fixture
def pipeline(data_in: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The pipeline with a fake collection, fake Qrels and a fake local adapter.

    The Published run puts the relevant Document first, so its nDCG@10 is 1.
    Ours puts it second, so its nDCG@10 is 1 / log2(3) = 0.631.
    """
    ids = _development_query_ids()

    def read_published_scores() -> Iterator[tuple[str, str, float]]:
        for query_id in ids:
            yield query_id, "relevant", 2.0
            yield query_id, "other", 1.0

    monkeypatch.setenv("JAVA_HOME", str(data_in))
    monkeypatch.setattr(published_run, "read_published_scores", read_published_scores)
    monkeypatch.setattr(local_bm25, "LocalBm25", FakeLocalBm25)
    monkeypatch.setattr(
        trec_dl,
        "queries",
        lambda: {query_id: f"text of {query_id}" for query_id in ids},
    )
    monkeypatch.setattr(
        trec_dl, "qrels", lambda: [(query_id, "relevant", 3) for query_id in ids]
    )
    monkeypatch.setattr(
        trec_dl,
        "document_texts",
        lambda doc_ids, advance: {doc_id: f"text of {doc_id}" for doc_id in doc_ids},
    )
    return data_in


def test_retrieve_writes_both_runs_and_compares_them(pipeline: Path) -> None:
    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 0, result.output
    for name in (LOCAL_RUN_NAME, PUBLISHED_RUN_NAME):
        assert len(read_run(paths.run_file("development", name))) == 10
        assert set(
            read_document_texts(paths.document_texts_file("development", name))
        ) == {
            "relevant",
            "other",
        }
    assert "0.631" in result.output
    assert "1.000" in result.output
    assert "7 min 3 s" in result.output
    assert "3.90 GB" in result.output


def test_retrieve_stops_with_a_message_without_java(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("JAVA_HOME")

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "JAVA_HOME" in result.output
    assert not paths.run_file("development", LOCAL_RUN_NAME).exists()


def test_retrieve_stops_with_a_message_when_the_published_run_is_malformed(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed() -> Iterator[tuple[str, str, float]]:
        raise published_run.PublishedRunError("run.jsonl:3: 'candidates'")
        yield  # pragma: no cover - makes this function a generator

    monkeypatch.setattr(published_run, "read_published_scores", malformed)

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "run.jsonl:3" in result.output
    assert not paths.run_file("development", PUBLISHED_RUN_NAME).exists()


def test_evaluate_shows_the_difference_of_each_query(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    for query_id in _development_query_ids():
        assert query_id in result.output
    assert "-0.369" in result.output


@pytest.fixture
def reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Reranker that gives every Candidate the same score."""
    from secondpass import bge

    monkeypatch.setattr(bge, "device", lambda: "cpu")
    monkeypatch.setattr(
        bge, "load_scorer", lambda: lambda query, texts: [1.0] * len(texts)
    )


def _find_only_ours(
    self: FakeLocalBm25, queries: Mapping[str, str], candidate_count: int
) -> Run:
    return {query_id: [ScoredCandidate("only-ours", 1.0)] for query_id in queries}


def test_rerank_reads_the_candidates_of_the_local_run(
    pipeline: Path, reranker: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeLocalBm25, "retrieve", _find_only_ours)
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["rerank"])

    assert result.exit_code == 0, result.output
    reranked = read_run(paths.run_file("development", "bge"))
    assert [
        candidate.doc_id for candidate in reranked[_development_query_ids()[0]]
    ] == ["only-ours"]
    assert runner.invoke(app, ["rerank"]).exit_code == 0
    assert runner.invoke(app, ["evaluate"]).exit_code == 0


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_a_reranked_run_of_an_older_first_stage_is_stale(
    pipeline: Path, reranker: None, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    runner.invoke(app, ["retrieve"])
    runner.invoke(app, ["rerank"])
    paths.run_file("development", LOCAL_RUN_NAME).unlink()
    monkeypatch.setattr(FakeLocalBm25, "retrieve", _find_only_ours)
    runner.invoke(app, ["retrieve"])
    old_run_text = paths.run_file("development", "bge").read_text()

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert "first_stage_runchanged" in _one_line(result.output)
    assert paths.run_file("development", "bge").read_text() == old_run_text
    assert not paths.scores_file("development").exists()


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_a_first_stage_run_with_other_settings_is_stale_for_later_steps(
    pipeline: Path, reranker: None, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    runner.invoke(app, ["retrieve"])
    monkeypatch.setitem(local_bm25.CONTROLS, "c", "0.75")

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert "bwas0.4,now0.75" in _one_line(result.output)


def test_evaluate_stops_at_a_run_file_that_no_command_writes(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])
    write_run(paths.run_file("development", "stray"), {}, tag="stray")

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "stray" in result.output
    assert "Delete" not in result.output


def test_retrieve_says_which_runs_it_keeps(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 0, result.output
    assert f"Kept the existing {LOCAL_RUN_NAME} run" in result.output


def _one_line(output: str) -> str:
    """The output without the line breaks that Rich adds to fit the terminal."""
    return "".join(output.split())


def test_retrieve_stops_when_a_setting_changed(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(app, ["retrieve"])
    path = paths.run_file("development", LOCAL_RUN_NAME)
    before = path.read_text()
    monkeypatch.setitem(local_bm25.CONTROLS, "c", "0.75")

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "bwas0.4,now0.75" in _one_line(result.output)
    assert "Delete" in result.output
    assert path.read_text() == before


def test_evaluate_asks_for_a_missing_first_stage_run_and_keeps_the_reranked_one(
    pipeline: Path, reranker: None
) -> None:
    runner.invoke(app, ["retrieve"])
    runner.invoke(app, ["rerank"])
    paths.run_file("development", LOCAL_RUN_NAME).unlink()

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "retrieve--subsetdevelopment" in _one_line(result.output)
    assert "Delete" not in result.output


def test_evaluate_asks_for_retrieve_when_the_document_texts_are_missing(
    pipeline: Path, reranker: None
) -> None:
    runner.invoke(app, ["retrieve"])
    runner.invoke(app, ["rerank"])
    paths.document_texts_file("development", LOCAL_RUN_NAME).unlink()

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "retrieve--subsetdevelopment" in _one_line(result.output)
    assert "Delete" not in result.output
