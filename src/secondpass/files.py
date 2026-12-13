"""Writing the files that a later command trusts."""

from pathlib import Path


def replace_file(path: Path, content: str) -> None:
    """Write `content` to a temporary file, which then takes the place of `path`.

    A program that stops halfway so leaves no half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(content)
    temporary_path.replace(path)
