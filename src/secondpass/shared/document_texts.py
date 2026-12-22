"""The document texts file: the text of the Candidates, one JSON object per line."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from secondpass.shared.files import read_json_lines, replace_file


def write_document_texts(path: Path, texts: Mapping[str, str]) -> None:
    """Write each document ID and its text as `{"doc_id": ..., "text": ...}`."""
    lines = (
        json.dumps({"doc_id": doc_id, "text": text}) + "\n"
        for doc_id, text in sorted(texts.items())
    )
    replace_file(path, "".join(lines))


def _id_and_text(row: dict[str, Any]) -> tuple[str, str]:
    doc_id, text = row.get("doc_id"), row.get("text")
    if not isinstance(doc_id, str) or not isinstance(text, str):
        raise ValueError("doc_id and text must be strings.")
    return doc_id, text


def read_document_texts(path: Path) -> dict[str, str]:
    """Read a document texts file as document ID to text."""
    return dict(read_json_lines(path, _id_and_text))
