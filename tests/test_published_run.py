import hashlib
import io
import json
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError

import pytest

from secondpass.first_stage import published_run
from secondpass.first_stage.published_run import (
    PublishedRunError,
    read_published_scores,
)
from secondpass.shared import paths

GOOD_LINE = json.dumps(
    {
        "query": {"qid": 19335, "text": "a test query"},
        "candidates": [
            {"docid": "8412684", "score": 30.5},
            {"docid": "8412687", "score": 29.25},
        ],
    }
)


def _pin(monkeypatch: pytest.MonkeyPatch, content: str) -> Path:
    """Make `content` the only pinned file, as if it were already downloaded."""
    path = paths.published_run_dir() / "run.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(content)
    sha256 = hashlib.sha256(content.encode()).hexdigest()
    monkeypatch.setattr(published_run, "FILES", {"run.jsonl": sha256})
    return path


def test_read_published_scores_gives_each_candidate_with_its_query_and_score(
    data_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin(monkeypatch, GOOD_LINE + "\n")

    assert list(read_published_scores()) == [
        ("19335", "8412684", 30.5),
        ("19335", "8412687", 29.25),
    ]


def test_a_malformed_line_is_an_error_with_its_file_and_line(
    data_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _pin(monkeypatch, GOOD_LINE + "\n" + '{"query": {}}\n')

    with pytest.raises(PublishedRunError, match=f"{path}:2"):
        list(read_published_scores())


def test_a_download_that_does_not_match_its_sha256_is_deleted(
    data_in: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(published_run, "FILES", {"run.jsonl": "0" * 64})
    monkeypatch.setattr(
        published_run.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(b"changed content"),
    )

    with pytest.raises(PublishedRunError, match="does not match its pinned SHA-256"):
        list(read_published_scores())
    assert not (paths.published_run_dir() / "run.jsonl").exists()


@pytest.mark.parametrize(
    "failure", [URLError("Connection refused"), IncompleteRead(b"half a file")]
)
def test_a_failed_download_is_an_error_that_names_the_file(
    data_in: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def no_network(url: str, timeout: float) -> io.BytesIO:
        raise failure

    monkeypatch.setattr(published_run, "FILES", {"run.jsonl": "0" * 64})
    monkeypatch.setattr(published_run.urllib.request, "urlopen", no_network)

    with pytest.raises(PublishedRunError, match=r"Could not download run\.jsonl"):
        list(read_published_scores())
