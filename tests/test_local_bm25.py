"""The PyTerrier adapter on five tiny documents, with real Java and no downloads.

The expected scores are computed by hand from Terrier's BM25 formula for
k1 = 0.9 and b = 0.4. After stopword removal and stemming, the five documents
have 19 tokens, so the average length is 3.8. "dog" is in d1 (3 tokens) and in
d2 (1 token), so its IDF is log2((5 - 2 + 0.5) / (2 + 0.5)) = 0.485427.
"""

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from secondpass.first_stage import local_bm25
from secondpass.first_stage.local_bm25 import JARS, LocalBm25
from secondpass.first_stage.retrieve import FirstStageError
from secondpass.shared import paths
from secondpass.shared.config import JavaSettings, require_java_home
from secondpass.shared.record import StaleFileError

pytestmark = pytest.mark.skipif(
    not all((paths.pyterrier_home() / jar).exists() for jar in JARS),
    reason="Needs Terrier's jars; `secondpass retrieve` downloads them.",
)

DOCUMENTS = [
    ("d1", "the running dogs and the cat"),
    ("d2", "a dog"),
    ("d3", "fish swim in the sea all day long"),
    ("d4", "birds fly over hills"),
    ("d5", "rain falls on green fields again"),
]


@pytest.fixture(autouse=True)
def _java() -> None:
    # Fail, not skip: a skip would let the commit hook pass without these tests.
    require_java_home(JavaSettings())


def _documents() -> Iterator[tuple[str, str]]:
    yield from DOCUMENTS


def _no_documents() -> Iterator[tuple[str, str]]:
    raise AssertionError("The index must not be built again.")


def test_scores_follow_bm25_with_k1_09_and_b_04(tmp_path: Path) -> None:
    run = LocalBm25(tmp_path / "index", _documents).retrieve({"q": "the dogs"}, 100)

    assert [candidate.doc_id for candidate in run["q"]] == ["d2", "d1"]
    assert [candidate.score for candidate in run["q"]] == pytest.approx(
        [0.564195, 0.505595], abs=1e-6
    )


def test_words_are_stemmed_and_query_syntax_is_plain_text(tmp_path: Path) -> None:
    stage = LocalBm25(tmp_path / "index", _documents)

    run = stage.retrieve({"stem": "runs", "colon": "define: bird?"}, 100)

    assert [candidate.doc_id for candidate in run["stem"]] == ["d1"]
    assert [candidate.doc_id for candidate in run["colon"]] == ["d4"]


def test_k_limits_the_candidates(tmp_path: Path) -> None:
    run = LocalBm25(tmp_path / "index", _documents).retrieve({"q": "dog"}, 1)

    assert [candidate.doc_id for candidate in run["q"]] == ["d2"]


def test_the_index_is_built_once_and_keeps_its_measurements(tmp_path: Path) -> None:
    first = LocalBm25(tmp_path / "index", _documents)
    first.retrieve({"q": "dog"}, 100)
    measurements = first.measurements()

    again = LocalBm25(tmp_path / "index", _no_documents)
    run = again.retrieve({"q": "dog"}, 100)

    assert [candidate.doc_id for candidate in run["q"]] == ["d2", "d1"]
    assert measurements is not None
    assert measurements.indexing_seconds > 0
    assert measurements.peak_memory_bytes > 10_000_000
    assert again.measurements() == measurements


def test_a_half_built_index_is_built_again(tmp_path: Path) -> None:
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "data.properties").write_text("broken")

    run = LocalBm25(tmp_path / "index", _documents).retrieve({"q": "dog"}, 100)

    assert [candidate.doc_id for candidate in run["q"]] == ["d2", "d1"]


def test_the_time_to_fetch_the_collection_is_not_indexing_time(tmp_path: Path) -> None:
    def slow_to_start() -> Iterator[tuple[str, str]]:
        time.sleep(3)  # as a download before the first Document
        yield from DOCUMENTS

    stage = LocalBm25(tmp_path / "index", slow_to_start)
    run = stage.retrieve({"q": "dog"}, 100)

    measurements = stage.measurements()
    assert measurements is not None
    assert measurements.indexing_seconds < 3
    assert [candidate.doc_id for candidate in run["q"]] == ["d2", "d1"]


def test_an_index_with_other_stopwords_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    LocalBm25(tmp_path / "index", _documents).retrieve({"q": "dog"}, 100)
    monkeypatch.setattr(local_bm25, "STOPWORDS", ["the"])

    with pytest.raises(
        StaleFileError, match="stopwords changed.*the same `retrieve` command"
    ):
        LocalBm25(tmp_path / "index", _no_documents).retrieve({"q": "dog"}, 100)

    assert (tmp_path / "index" / "data.properties").exists()


def test_a_second_build_stops_and_leaves_the_first_one_alone(tmp_path: Path) -> None:
    def documents_with_a_second_build_in_between() -> Iterator[tuple[str, str]]:
        second = LocalBm25(tmp_path / "index", _no_documents)
        with pytest.raises(FirstStageError, match="Another command is building"):
            second.retrieve({"q": "dog"}, 100)
        yield from DOCUMENTS

    first = LocalBm25(tmp_path / "index", documents_with_a_second_build_in_between)

    run = first.retrieve({"q": "dog"}, 100)

    assert [candidate.doc_id for candidate in run["q"]] == ["d2", "d1"]


def test_a_build_that_raises_is_not_marked_as_complete(tmp_path: Path) -> None:
    def documents_until_the_read_fails() -> Iterator[tuple[str, str]]:
        yield from DOCUMENTS
        raise OSError("the collection could not be read")

    stage = LocalBm25(tmp_path / "index", documents_until_the_read_fails)

    with pytest.raises(OSError, match="could not be read"):
        stage.retrieve({"q": "dog"}, 3)

    assert stage.measurements() is None


class _IndexerThatWritesNothing:
    """Terrier's indexer when a build fails without an error."""

    def index(self, documents: Iterator[dict[str, str]]) -> None:
        for _ in documents:
            pass


class _IndexError(Exception):
    """Stands in for jnius.JavaException, which needs a running JVM."""


class _IndexFactory:
    @staticmethod
    def of(path: str) -> None:
        # The message that Terrier 5.11 gave for such a build on Python 3.13.
        raise _IndexError(f"Could not load an index for ref {path}")


class _TerrierWhoseBuildFailsSilently:
    """The parts of PyTerrier that a build uses."""

    class TerrierStemmer:
        porter = "porter"

    IndexFactory = _IndexFactory

    @staticmethod
    def IterDictIndexer(*_args: object, **_kwargs: object) -> _IndexerThatWritesNothing:  # noqa: N802 - PyTerrier's name
        return _IndexerThatWritesNothing()


def test_a_build_that_fails_without_an_error_is_not_marked_as_complete(
    tmp_path: Path,
) -> None:
    stage = LocalBm25(tmp_path / "index", lambda: iter(DOCUMENTS))

    with pytest.raises(_IndexError, match="Could not load an index"):
        stage._build(_TerrierWhoseBuildFailsSilently())  # noqa: SLF001 - the seam for a fake Terrier

    assert stage.measurements() is None
