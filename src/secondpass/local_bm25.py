"""Adapter for our own BM25: a PyTerrier index of the whole collection.

PyTerrier starts Java inside this process. The first use downloads Terrier's
Java files into `local/pyterrier/`.
"""

import ctypes
import json
import os
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from secondpass import paths
from secondpass.first_stage import LOCAL_RUN, Measurements
from secondpass.runs import Run, ScoredCandidate, rank

# Pinned: without a version, PyTerrier asks Maven for the newest one on every
# start. https://repo1.maven.org/maven2/org/terrier/
TERRIER_VERSION = "5.11"
HELPER_VERSION = "0.0.8"
TERRIER_JAR = f"terrier-assemblies-{TERRIER_VERSION}-jar-with-dependencies.jar"

# The Anserini values (AGENTS.md, BM25). Terrier calls b "c"; it ignores a
# "bm25.b" property without an error.
CONTROLS = {"bm25.k_1": "0.9", "c": "0.4"}

# Lucene's EnglishAnalyzer.ENGLISH_STOP_WORDS_SET, 33 words.
STOPWORDS = (
    "a an and are as at be but by for if in into is it no not of on or such that "
    "the their then there these they this to was will with"
).split()

# Written after the build succeeds, so it also marks the index as complete.
MEASUREMENTS_FILE = "measurements.json"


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

    name = LOCAL_RUN

    def __init__(
        self, index_dir: Path, documents: Callable[[], Iterable[tuple[str, str]]]
    ) -> None:
        """`documents` gives each document ID and text. It is read only to build."""
        self._index_dir = index_dir
        self._documents = documents

    def measurements(self) -> Measurements | None:
        """The indexing time and peak memory of the saved index."""
        path = self._index_dir / MEASUREMENTS_FILE
        if not path.exists():
            return None
        return Measurements(**json.loads(path.read_text()))

    def retrieve(self, queries: Mapping[str, str], k: int) -> Run:
        """Search the index, which is built first if it is not complete."""
        pt = _pyterrier()
        import pandas as pd

        if self.measurements() is None:
            self._build(pt)
        index = pt.IndexFactory.of(str(self._index_dir / "data.properties"))
        # Tokenise first: Terrier reads "define: x" as a search in a field.
        search = pt.rewrite.tokenise() >> pt.terrier.Retriever(
            index, wmodel="BM25", controls=CONTROLS, num_results=k
        )
        found = search.transform(
            pd.DataFrame(list(queries.items()), columns=["qid", "query"])
        )
        by_query: dict[str, list[ScoredCandidate]] = {}
        for row in found.itertuples():
            by_query.setdefault(row.qid, []).append(
                ScoredCandidate(row.docno, float(row.score))
            )
        return {query_id: rank(c) for query_id, c in by_query.items()}

    def _build(self, pt: Any) -> None:  # noqa: ANN401 - PyTerrier has no types
        shutil.rmtree(self._index_dir, ignore_errors=True)
        self._index_dir.mkdir(parents=True)
        indexer = pt.IterDictIndexer(
            str(self._index_dir),
            stemmer=pt.TerrierStemmer.porter,
            stopwords=STOPWORDS,
            meta={"docno": 20},
            # No lookup from document ID back to the document is needed.
            meta_reverse=[],
        )
        started = time.perf_counter()
        indexer.index({"docno": d, "text": t} for d, t in self._documents())
        measured = Measurements(time.perf_counter() - started, _peak_memory_bytes())
        (self._index_dir / MEASUREMENTS_FILE).write_text(
            json.dumps(asdict(measured)) + "\n"
        )
