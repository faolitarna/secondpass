from pathlib import Path

import pytest

from secondpass.shared.document_texts import read_document_texts, write_document_texts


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
