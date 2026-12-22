from pathlib import Path

import pytest

from secondpass.shared.document_texts import read_document_texts, write_document_texts
from secondpass.shared.files import InvalidDataError


def test_document_texts_file_keeps_each_text_exactly(tmp_path: Path) -> None:
    texts = {
        "d2": 'A "quoted" text with a newline\nand a tab\t.',
        "d1": "Zürich, café, 東京",
    }
    path = tmp_path / "document_texts" / "development.jsonl"

    write_document_texts(path, texts)

    assert len(path.read_text().splitlines()) == 2
    assert read_document_texts(path) == texts


def test_an_interrupted_write_keeps_the_old_document_texts_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "document_texts.jsonl"
    write_document_texts(path, {"d1": "old text"})
    write_text = Path.write_text

    def stop_halfway(file: Path, content: str) -> None:
        write_text(file, content[: len(content) // 2])
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", stop_halfway)

    with pytest.raises(KeyboardInterrupt):
        write_document_texts(path, {"d2": "new text"})
    assert read_document_texts(path) == {"d1": "old text"}


@pytest.mark.parametrize(
    "damaged_line",
    ["{", "[]", '{"doc_id": "d2"}', '{"doc_id": "d2", "text": 5}'],
    ids=["cut-off", "not-an-object", "missing-text", "text-is-a-number"],
)
def test_a_damaged_document_texts_file_names_the_file_and_the_line(
    tmp_path: Path, damaged_line: str
) -> None:
    path = tmp_path / "document_texts.jsonl"
    write_document_texts(path, {"d1": "good text"})
    path.write_text(path.read_text() + damaged_line + "\n")

    with pytest.raises(InvalidDataError, match=r"document_texts\.jsonl, line 2"):
        read_document_texts(path)


def test_a_document_texts_file_that_is_not_text_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "document_texts.jsonl"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(InvalidDataError, match=r"document_texts\.jsonl"):
        read_document_texts(path)
