"""Adapter for our own BM25: a PyTerrier index of the whole collection.

PyTerrier starts Java inside this process. The first use downloads Terrier's
Java files into `local/pyterrier/`.
"""

import contextlib
import ctypes
import fcntl
import itertools
import os
import shutil
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from secondpass.first_stage.retrieve import (
    LOCAL_RUN_NAME,
    FirstStageError,
    Measurements,
    queries_checksum,
)
from secondpass.shared import paths, trec_dl
from secondpass.shared.record import check_record, save_record
from secondpass.shared.runs import Run, top_candidates

# Pinned: without a version, PyTerrier asks Maven for the newest one on every
# start. https://repo1.maven.org/maven2/org/terrier/
TERRIER_VERSION = "5.11"
HELPER_VERSION = "0.0.8"
# The two Java files that PyTerrier downloads on first use.
JARS = (
    f"terrier-assemblies-{TERRIER_VERSION}-jar-with-dependencies.jar",
    f"terrier-python-helper-{HELPER_VERSION}.jar",
)

# The Anserini values (docs/reranker-comparison-design-and-predictions.md,
# section "First stage"). Terrier calls b "c"; it ignores a
# "bm25.b" property without an error.
CONTROLS = {"bm25.k_1": "0.9", "c": "0.4"}

# Lucene's EnglishAnalyzer.ENGLISH_STOP_WORDS_SET, 33 words.
STOPWORDS = (
    "a an and are as at be but by for if in into is it no not of on or such that "
    "the their then there these they this to was will with"
).split()

STEMMER = "porter"
WEIGHTING_MODEL = "BM25"
# The file of the index that Terrier opens.
PROPERTIES_FILE = "data.properties"

# The longest document ID the index can hold.
DOC_ID_LENGTH = 20

# Written after the build succeeds, so it also marks the index as complete.
MEASUREMENTS_FILE = "measurements.json"


def index_record() -> dict[str, object]:
    """The settings and inputs of the index."""
    return {
        "collection": trec_dl.COLLECTION,
        "terrier": TERRIER_VERSION,
        "stemmer": STEMMER,
        "weighting_model": WEIGHTING_MODEL,
        "stopwords": " ".join(STOPWORDS),
        "document_id_length": DOC_ID_LENGTH,
    }


def run_record(queries: Mapping[str, str], candidate_count: int) -> dict[str, object]:
    """The settings and inputs of a Run of this adapter, the index included."""
    # Every control, under the names that
    # docs/reranker-comparison-design-and-predictions.md uses.
    names = {"bm25.k_1": "k1", "c": "b"}
    controls = {names.get(key, key): value for key, value in CONTROLS.items()}
    return (
        index_record()
        | controls
        | {
            "candidates": candidate_count,
            "queries": queries_checksum(queries),
        }
    )


def _peak_memory_bytes() -> int:
    """The macOS "peak memory footprint" of this process, Java included.

    It reads `ri_lifetime_max_phys_footprint` from `struct rusage_info_v4` in
    <sys/resource.h>: a 16-byte UUID, then 8-byte fields, of which it is the 29th.
    """
    buffer = (ctypes.c_uint64 * 64)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buffer)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return int(buffer[2 + 28])


@contextlib.contextmanager
def _build_lock(index_dir: Path) -> Generator[None]:
    """Let only one program at a time build the index.

    A build deletes the index folder first, so a second one would destroy the
    first. The system releases the lock when the program ends, however it ends.
    """
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    with index_dir.with_name(f"{index_dir.name}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise FirstStageError(
                f"Another command is building {index_dir}. Wait until it ends, "
                "then run this one again."
            ) from err
        yield


def _documents_until_read_error(
    documents: Iterable[tuple[str, str]], errors: list[Exception]
) -> Iterator[dict[str, str]]:
    """Give each document to the indexer as a record, until a read error.

    PyTerrier reads the documents in a thread of its own, so an error there
    never reaches the caller. This puts the error in `errors` instead, and
    ends the documents, so that the build can raise it.
    """
    try:
        for doc_id, text in documents:
            yield {"docno": doc_id, "text": text}
    except Exception as err:  # noqa: BLE001 - the build raises it again
        errors.append(err)


def _pyterrier() -> Any:  # noqa: ANN401 - PyTerrier has no types
    # PyTerrier reads its home folder from the environment.
    os.environ["PYTERRIER_HOME"] = str(paths.pyterrier_home())
    import pyterrier as pt

    if not pt.java.started():
        pt.terrier.set_version(TERRIER_VERSION)
        pt.terrier.set_helper_version(HELPER_VERSION)
    return pt


class LocalBm25:
    """The First stage that indexes the collection and searches it with BM25."""

    name = LOCAL_RUN_NAME

    def __init__(
        self, index_dir: Path, documents: Callable[[], Iterable[tuple[str, str]]]
    ) -> None:
        """`documents` gives each document ID and text. It is read only to build."""
        self._index_dir = index_dir
        self._documents = documents

    def measurements(self) -> Measurements | None:
        """The indexing time and peak memory of the saved index."""
        return Measurements.load(self._index_dir / MEASUREMENTS_FILE)

    def run_record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        """What `retrieve` makes a Run from."""
        return run_record(queries, candidate_count)

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
        """Search the index, which is built first if it is not complete.

        A complete index that is stale stops the search.
        """
        self._stop_if_index_is_stale()
        pt = _pyterrier()
        self._build_index_if_missing(pt)
        results = self._search_index(pt, queries, candidate_count)
        return top_candidates(results, list(queries), candidate_count)

    def _index_is_complete(self) -> bool:
        """A build writes the measurements last."""
        return self.measurements() is not None

    def _stop_if_index_is_stale(self) -> None:
        """Check a complete index. A missing one is built, so it cannot be stale."""
        if not self._index_is_complete():
            return
        check_record(
            self._index_dir / PROPERTIES_FILE,
            index_record(),
            path_to_delete=self._index_dir,
            # The adapter does not know the subset of the command.
            command="the same `retrieve` command",
        )

    def _build_index_if_missing(self, pt: Any) -> None:  # noqa: ANN401 - no types
        if self._index_is_complete():
            return
        with _build_lock(self._index_dir):
            # Another build may have ended since the check above.
            if not self._index_is_complete():
                self._build(pt)

    def _search_index(
        self,
        pt: Any,  # noqa: ANN401 - PyTerrier has no types
        queries: Mapping[str, str],
        candidate_count: int,
    ) -> list[tuple[str, str, float]]:
        """The k best documents of each Query, as (query ID, document ID, score)."""
        import pandas as pd

        index = pt.IndexFactory.of(str(self._index_dir / PROPERTIES_FILE))
        # Tokenise first: Terrier reads "define: x" as a search in a field.
        search = pt.rewrite.tokenise() >> pt.terrier.Retriever(
            index,
            wmodel=WEIGHTING_MODEL,
            controls=CONTROLS,
            num_results=candidate_count,
        )
        result_table = search.transform(
            pd.DataFrame(list(queries.items()), columns=["qid", "query"])
        )
        return [
            (row.qid, row.docno, float(row.score)) for row in result_table.itertuples()
        ]

    def _build(self, pt: Any) -> None:  # noqa: ANN401 - PyTerrier has no types
        if self._index_dir.exists():
            shutil.rmtree(self._index_dir)
        self._index_dir.mkdir(parents=True)
        indexer = pt.IterDictIndexer(
            str(self._index_dir),
            stemmer=getattr(pt.TerrierStemmer, STEMMER),
            stopwords=STOPWORDS,
            # Room for a document ID; MS MARCO's have at most 7 characters.
            meta={"docno": DOC_ID_LENGTH},
            # No lookup from document ID back to the document is needed.
            meta_reverse=[],
        )
        documents = iter(self._documents())
        # The first Document is read before the timer starts: on a new clone,
        # that read downloads the whole collection.
        first_document = list(itertools.islice(documents, 1))
        started = time.perf_counter()
        read_errors: list[Exception] = []
        try:
            indexer.index(
                _documents_until_read_error(
                    itertools.chain(first_document, documents), read_errors
                )
            )
        finally:
            # The read error is the cause, also when Terrier then fails on the
            # shorter input. Python keeps Terrier's error as its context.
            if read_errors:
                raise read_errors[0]
        measurements = Measurements(time.perf_counter() - started, _peak_memory_bytes())
        # Terrier can return from a failed build without an error. Opening the
        # index fails then, so that it is not marked as complete.
        pt.IndexFactory.of(str(self._index_dir / PROPERTIES_FILE))
        save_record(self._index_dir / PROPERTIES_FILE, index_record())
        measurements.save(self._index_dir / MEASUREMENTS_FILE)
