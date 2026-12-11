"""The passages file: the text of the Candidates, one JSON object per line."""

import json
from collections.abc import Mapping
from pathlib import Path


def write_passages(path: Path, texts: Mapping[str, str]) -> None:
    """Write each document ID and its text as `{"doc_id": ..., "text": ...}`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for doc_id, text in sorted(texts.items()):
            f.write(json.dumps({"doc_id": doc_id, "text": text}) + "\n")


def read_passages(path: Path) -> dict[str, str]:
    """Read a passages file as document ID to text."""
    with path.open() as f:
        return {row["doc_id"]: row["text"] for row in map(json.loads, f)}
