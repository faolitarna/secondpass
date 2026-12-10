"""Adapter for the Published run: castorini's BM25 top 100 for TREC DL 2019 and 2020.

The files come from the Hugging Face dataset castorini/rank_llm_data. Their
nDCG@10 (0.5058 for 2019, 0.4796 for 2020) matches Anserini's BM25 with
k1 = 0.9 and b = 0.4. The dataset states no license, so the files stay in
`local/`. The function downloads on first use, so tests do not call it.
"""

import hashlib
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from secondpass.paths import LOCAL_DIR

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
FOLDER = LOCAL_DIR / "published_run"
TIMEOUT_SECONDS = 120


class PublishedRunError(ValueError):
    """A Published run file is not the file we pinned, or a line is malformed."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download(name: str, sha256: str) -> Path:
    path = FOLDER / name
    if path.exists() and _sha256(path) == sha256:
        return path
    FOLDER.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=TIMEOUT_SECONDS) as r:  # noqa: S310 - fixed https URL
        path.write_bytes(r.read())
    if _sha256(path) != sha256:
        path.unlink()
        raise PublishedRunError(f"{name} does not match its pinned SHA-256.")
    return path


def scored_docs() -> Iterator[tuple[str, str, float]]:
    """The Published run of both years, as (query ID, document ID, BM25 score)."""
    for name, sha256 in FILES.items():
        path = _download(name, sha256)
        with path.open() as f:
            for number, line in enumerate(f, start=1):
                try:
                    row = json.loads(line)
                    query_id = str(row["query"]["qid"])
                    for c in row["candidates"]:
                        yield query_id, str(c["docid"]), float(c["score"])
                except (KeyError, TypeError, ValueError) as err:
                    raise PublishedRunError(f"{path}:{number}: {err}") from err
