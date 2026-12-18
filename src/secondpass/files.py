"""Reading and writing the files that a later command trusts."""

import math
from pathlib import Path


class InvalidDataError(ValueError):
    """A data file contains malformed or invalid values."""


def check_duration(field: str, value: object) -> None:
    """Reject values that cannot represent a measured duration in seconds."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
        or not math.isfinite(value)
    ):
        raise ValueError(f"{field} must be a finite, non-negative number.")


def replace_file(path: Path, content: str) -> None:
    """Write `content` to a temporary file, which then takes the place of `path`.

    A program that stops halfway so leaves no half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(content)
    temporary_path.replace(path)
