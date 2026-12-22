"""The record of a saved file: the settings and inputs that made it.

A command that keeps or uses a saved file builds the record again from the
current code and compares the two. If they differ, the file is stale, and the
command stops. A change of code that changes no value in a record is not found.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from secondpass.shared.files import read_json_object, replace_file

# A longer pair of values, such as two checksums, tells the reader nothing.
SHOWN_LENGTH = 40


class StaleFileError(ValueError):
    """A saved file was made with other settings or inputs than the current ones."""


def checksum(data: bytes) -> str:
    """A short text that changes when the data changes: the SHA-256."""
    return hashlib.sha256(data).hexdigest()


def file_checksum(path: Path) -> str:
    """The checksum of an input file. A missing file matches no record."""
    return checksum(path.read_bytes()) if path.exists() else "missing"


def command_hint(step: str, subset: str) -> str:
    """The command that a message tells the user to run."""
    return f"`secondpass {step} --subset {subset}`"


def _record_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.record.json")


def save_record(output: Path, record: Mapping[str, object]) -> None:
    """Keep the record next to the file that it describes."""
    replace_file(_record_path(output), json.dumps(dict(record), indent=2) + "\n")


def _difference(name: str, old: object, new: object) -> str:
    if len(f"{old}{new}") <= SHOWN_LENGTH:
        return f"{name} was {old}, now {new}"
    return f"{name} changed"


def check_record(
    output: Path, record: Mapping[str, object], path_to_delete: Path, command: str
) -> None:
    """Stop if `output` was not made with `record`.

    The message names what changed, then `path_to_delete`, and then the `command` that
    makes the file again. A damaged record raises `InvalidDataError`: it cannot show
    whether the settings changed.
    """
    path = _record_path(output)
    if path.exists():
        saved = read_json_object(path, dict)
        names = sorted(saved.keys() | record.keys())
        changed = [name for name in names if saved.get(name) != record.get(name)]
        if not changed:
            return
        reason = "; ".join(
            _difference(name, saved.get(name), record.get(name)) for name in changed
        )
    else:
        reason = "it has no record of what made it"
    raise StaleFileError(
        f"{output} is stale: {reason}. Delete {path_to_delete} and run {command} again."
    )
