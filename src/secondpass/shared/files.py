"""Reading and writing the files that a later command trusts."""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

# What `json.loads` and a `parse` function raise for malformed or invalid values.
_PARSE_ERRORS = (KeyError, OverflowError, TypeError, ValueError)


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


def _json_object(text: str) -> dict[str, Any]:
    values = json.loads(text)
    if not isinstance(values, dict):
        raise ValueError("expected a JSON object")
    return values


def read_json_object[T](path: Path, parse: Callable[[dict[str, Any]], T]) -> T:
    """Give the JSON object in a file to `parse`, and return what it makes.

    Raise `InvalidDataError` with the path if the file holds something else, or if
    `parse` refuses the values.
    """
    try:
        return parse(_json_object(path.read_text()))
    except _PARSE_ERRORS as err:
        raise InvalidDataError(f"{path}: {err}") from err


def read_json_lines[T](path: Path, parse: Callable[[dict[str, Any]], T]) -> list[T]:
    """Give the JSON object on each line of a file to `parse`, and skip empty lines.

    Errors are as in `read_json_object`, and also name the line. A file that is not
    text has no lines, so its error names only the path.
    """
    try:
        lines = path.read_text().splitlines()
    except UnicodeDecodeError as err:
        raise InvalidDataError(f"{path}: {err}") from err
    parsed = []
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            parsed.append(parse(_json_object(line)))
        except _PARSE_ERRORS as err:
            raise InvalidDataError(f"{path}, line {number}: {err}") from err
    return parsed


def replace_file(path: Path, content: str) -> None:
    """Write `content` to a temporary file, which then takes the place of `path`.

    A program that stops halfway so leaves no half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(content)
    temporary_path.replace(path)
