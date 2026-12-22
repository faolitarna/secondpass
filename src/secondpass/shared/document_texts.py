"""The document texts file: the text of the Candidates, one JSON object per line."""

import json
from collections.abc import Mapping
from pathlib import Path

from secondpass.shared.files import replace_file


def write_document_texts(path: Path, texts: Mapping[str, str]) -> None:
    """Write each document ID and its text as `{"doc_id": ..., "text": ...}`."""
    lines = (
        json.dumps({"doc_id": doc_id, "text": text}) + "\n"
        for doc_id, text in sorted(texts.items())
    )
    replace_file(path, "".join(lines))


def read_document_texts(path: Path) -> dict[str, str]:
    """Read a document texts file as document ID to text."""
    with path.open() as texts_file:
        return {row["doc_id"]: row["text"] for row in map(json.loads, texts_file)}
