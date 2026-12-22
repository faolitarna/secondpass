"""Adapter for the Published run: castorini's BM25 top 100 for TREC DL 2019 and 2020.

Castorini made it with Pyserini.

The files come from the Hugging Face dataset castorini/rank_llm_data. Their
nDCG@10 (0.5058 for 2019, 0.4796 for 2020) matches Anserini's BM25 with
k1 = 0.9 and b = 0.4. The dataset states no license, so the files stay in
`local/`. `read_published_scores` downloads on first use, so tests replace it or
its files.
"""

import json
import urllib.request
from collections.abc import Iterator, Mapping
from http.client import HTTPException
from pathlib import Path

from secondpass.first_stage.retrieve import PUBLISHED_RUN_NAME, queries_checksum
from secondpass.shared import paths
from secondpass.shared.record import checksum, file_checksum
from secondpass.shared.runs import Run, top_candidates

# https://huggingface.co/datasets/castorini/rank_llm_data, pinned to one commit.
REVISION = "39db0a25a552dd2a12012df22029686bf7fdc050"
BASE_URL = (
    f"https://huggingface.co/datasets/castorini/rank_llm_data/resolve/{REVISION}"
    "/retrieve_results/BM25"
)
# File name and its SHA-256, from the Hugging Face paths-info API.
FILES = {
    "retrieve_results_dl19_top100.jsonl": (
        "ec396c5725d0cec98739de9aff9fd6785da09e56fd21bee5b52dc19806f06899"
    ),
    "retrieve_results_dl20_top100.jsonl": (
        "ab556a0cf16f868759c77db68eed99da42345e3298fd423850b8c6e0f518e0ed"
    ),
}
TIMEOUT_SECONDS = 120


class PublishedRunError(ValueError):
    """A Published run file cannot be downloaded, is not the pinned one or is broken."""


def _download(name: str, sha256: str) -> Path:
    folder = paths.published_run_dir()
    path = folder / name
    if file_checksum(path) == sha256:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{name}"
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed https URL
            content = response.read()
    # OSError: no connection or a timeout. HTTPException: a cut-off answer.
    except (OSError, HTTPException) as err:
        raise PublishedRunError(
            f"Could not download {name}: {err}. Check the network and run the "
            "command again."
        ) from err
    path.write_bytes(content)
    if file_checksum(path) != sha256:
        path.unlink()
        raise PublishedRunError(f"{name} does not match its pinned SHA-256.")
    return path


def read_published_scores() -> Iterator[tuple[str, str, float]]:
    """The Published run of both years, as (query ID, document ID, BM25 score)."""
    for name, sha256 in FILES.items():
        yield from _parse_result_file(_download(name, sha256))


def _parse_result_file(path: Path) -> Iterator[tuple[str, str, float]]:
    """The scores of one result file: one Query and its candidates on each line."""
    with path.open() as result_file:
        for line_number, line in enumerate(result_file, start=1):
            try:
                row = json.loads(line)
                query_id = str(row["query"]["qid"])
                for candidate in row["candidates"]:
                    yield query_id, str(candidate["docid"]), float(candidate["score"])
            except (KeyError, TypeError, ValueError) as err:
                raise PublishedRunError(f"{path}:{line_number}: {err}") from err


def run_record(queries: Mapping[str, str], candidate_count: int) -> dict[str, object]:
    """The settings and inputs of a Run of this adapter."""
    return {
        "revision": REVISION,
        "files": checksum(json.dumps(FILES).encode()),
        "candidates": candidate_count,
        "queries": queries_checksum(queries),
    }


class PublishedBm25:
    """The First stage that reads the Published run."""

    name = PUBLISHED_RUN_NAME

    def run_record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        """What `retrieve` makes a Run from."""
        return run_record(queries, candidate_count)

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
        """The best k Candidates of each Query, from the published scores."""
        return top_candidates(read_published_scores(), list(queries), candidate_count)

    def measurements(self) -> None:
        """We did not build its index, so there is nothing to report."""
        return None
