from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from typer.testing import CliRunner

from secondpass import local_bm25, paths, published_run, trec_dl
from secondpass.cli import app
from secondpass.first_stage import LOCAL_RUN, PUBLISHED_RUN, Measurements
from secondpass.passages import read_passages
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

    name = LOCAL_RUN

    def __init__(self, index_dir: Path, documents: object) -> None:
        pass

    def retrieve(self, queries: Mapping[str, str], k: int) -> Run:
        return {
            q: [ScoredCandidate("other", 2.0), ScoredCandidate("relevant", 1.0)]
            for q in queries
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

    def scored_docs() -> Iterator[tuple[str, str, float]]:
        for q in ids:
            yield q, "relevant", 2.0
            yield q, "other", 1.0

    monkeypatch.setenv("JAVA_HOME", str(data_in))
    monkeypatch.setattr(published_run, "scored_docs", scored_docs)
    monkeypatch.setattr(local_bm25, "LocalBm25", FakeLocalBm25)
    monkeypatch.setattr(trec_dl, "queries", lambda: {q: f"text of {q}" for q in ids})
    monkeypatch.setattr(trec_dl, "qrels", lambda: [(q, "relevant", 3) for q in ids])
    monkeypatch.setattr(
        trec_dl,
        "passages",
        lambda doc_ids, advance: {d: f"text of {d}" for d in doc_ids},
    )
    return data_in


def test_retrieve_writes_both_runs_and_compares_them(pipeline: Path) -> None:
    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 0, result.output
    for name in (LOCAL_RUN, PUBLISHED_RUN):
        assert len(read_run(paths.run_file("development", name))) == 10
        assert set(read_passages(paths.passages_file("development", name))) == {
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
    assert not paths.run_file("development", LOCAL_RUN).exists()


def test_retrieve_stops_with_a_message_when_the_published_run_is_malformed(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed() -> Iterator[tuple[str, str, float]]:
        raise published_run.PublishedRunError("run.jsonl:3: 'candidates'")
        yield  # pragma: no cover - makes this function a generator

    monkeypatch.setattr(published_run, "scored_docs", malformed)

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "run.jsonl:3" in result.output
    assert not paths.run_file("development", PUBLISHED_RUN).exists()


def test_evaluate_shows_the_difference_of_each_query(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    for query_id in _development_query_ids():
        assert query_id in result.output
    assert "-0.369" in result.output


def test_rerank_reads_the_candidates_of_the_local_run(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from secondpass import bge

    monkeypatch.setattr(bge, "device", lambda: "cpu")
    monkeypatch.setattr(bge, "load_scorer", lambda: lambda q, texts: [1.0] * len(texts))
    write_run(
        paths.run_file("development", LOCAL_RUN),
        {q: [ScoredCandidate("only-ours", 1.0)] for q in _development_query_ids()},
        tag=LOCAL_RUN,
    )
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["rerank"])

    assert result.exit_code == 0, result.output
    reranked = read_run(paths.run_file("development", "bge"))
    assert [c.doc_id for c in reranked[_development_query_ids()[0]]] == ["only-ours"]


def test_rerank_stops_when_its_run_is_for_other_candidates(
    pipeline: Path,
) -> None:
    runner.invoke(app, ["retrieve"])
    old = {q: [ScoredCandidate("old-candidate", 1.0)] for q in _development_query_ids()}
    write_run(paths.run_file("development", "bge"), old, tag="bge")

    result = runner.invoke(app, ["rerank"])

    assert result.exit_code == 1
    assert "Delete" in result.output
    assert read_run(paths.run_file("development", "bge")) == old


def test_retrieve_says_which_runs_it_keeps(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 0, result.output
    assert f"Kept the existing {LOCAL_RUN} run" in result.output
