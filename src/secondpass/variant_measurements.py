"""What a Variant Run measured about itself: the hardware and the load time.

`make_variant_run` writes the file next to the run file. The latency report
reads it with `read_variant_measurements`.
"""

import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

from secondpass import paths
from secondpass.files import InvalidDataError, check_duration, replace_file

# `sysctl` answers at once; a longer wait means that it is stuck.
SYSCTL_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class VariantMeasurements:
    """The machine of a Variant Run, and how long it took to load the model.

    Each value is `None` when it is unknown or does not apply. `torch_device` and
    `load_seconds` apply to the local Variant only. `load_seconds` is `None` when
    the load included a download.
    """

    chip: str | None
    macos: str | None
    torch_device: str | None
    load_seconds: float | None

    def save(self, path: Path) -> None:
        """Write the values as JSON."""
        replace_file(path, json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self | None:
        """Read what `save` wrote, or None if there is no file."""
        if not path.exists():
            return None
        try:
            values = json.loads(path.read_text())
            if not isinstance(values, dict):
                raise ValueError("expected a JSON object")
            for field in ("chip", "macos", "torch_device"):
                if values.get(field) is not None and not isinstance(values[field], str):
                    raise ValueError(
                        f"invalid field '{field}': expected a string or null"
                    )
            seconds = values.get("load_seconds")
            if seconds is not None:
                check_duration("load_seconds", seconds)
            return cls(**values)
        except (TypeError, ValueError, OverflowError) as err:
            raise InvalidDataError(f"{path}: {err}") from err


def detect_chip() -> str | None:
    """The CPU brand string from `sysctl`, or `None` when it cannot be read."""
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
            timeout=SYSCTL_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


def detect_macos() -> str | None:
    """The macOS version, or `None` when this is not macOS."""
    return platform.mac_ver()[0] or None


def measure_variant(
    torch_device: Callable[[], str] | None,
    load_seconds: float | None,
) -> VariantMeasurements:
    """Record this machine, the Variant device and the measured load time."""
    return VariantMeasurements(
        chip=detect_chip(),
        macos=detect_macos(),
        torch_device=torch_device() if torch_device else None,
        load_seconds=load_seconds,
    )


def read_variant_measurements(subset: str, name: str) -> VariantMeasurements | None:
    """Read the measurements beside the Call log, if there are any."""
    return VariantMeasurements.load(paths.variant_measurements_file(subset, name))
