from pathlib import Path

from secondpass.passages import read_passages, write_passages


def test_passages_file_keeps_each_text_exactly(tmp_path: Path) -> None:
    texts = {
        "d2": 'A "quoted" text with a newline\nand a tab\t.',
        "d1": "Zürich, café, 東京",
    }
    path = tmp_path / "passages" / "development.jsonl"

    write_passages(path, texts)

    assert len(path.read_text().splitlines()) == 2
    assert read_passages(path) == texts
