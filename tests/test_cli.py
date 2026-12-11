from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from secondpass import paths, published_run, trec_dl
from secondpass.cli import app
from secondpass.passages import read_passages
from secondpass.runs import ScoredCandidate, write_run

runner = CliRunner()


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


@pytest.fixture
def results_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send every output of the commands to `tmp_path`."""
    monkeypatch.setattr(paths, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(paths, "LOCAL_DIR", tmp_path / "local")
    return tmp_path


def test_retrieve_keeps_an_existing_run_and_builds_only_the_missing_passages(
    results_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_path = paths.run_file("dev", "bm25-published")
    write_run(run_path, {"q1": [ScoredCandidate("d1", 2.0)]}, tag="bm25-published")
    before = run_path.read_text()

    def no_published_run() -> Iterator[tuple[str, str, float]]:
        raise AssertionError("The Published run must not be read again.")

    def fake_passages(
        doc_ids: set[str], advance: Callable[[int], None]
    ) -> dict[str, str]:
        return {doc_id: f"text of {doc_id}" for doc_id in doc_ids}

    monkeypatch.setattr(published_run, "scored_docs", no_published_run)
    monkeypatch.setattr(trec_dl, "passages", fake_passages)

    result = runner.invoke(app, ["retrieve", "--subset", "dev"])

    assert result.exit_code == 0, result.output
    assert run_path.read_text() == before
    assert read_passages(paths.passages_file("dev")) == {"d1": "text of d1"}


def test_retrieve_stops_with_a_message_when_the_published_run_is_malformed(
    results_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed() -> Iterator[tuple[str, str, float]]:
        raise published_run.PublishedRunError("run.jsonl:3: 'candidates'")
        yield  # pragma: no cover - makes this function a generator

    monkeypatch.setattr(published_run, "scored_docs", malformed)

    result = runner.invoke(app, ["retrieve", "--subset", "dev"])

    assert result.exit_code == 1
    assert "run.jsonl:3" in result.output
    assert not paths.run_file("dev", "bm25-published").exists()
