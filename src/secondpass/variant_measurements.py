"""What a Variant Run measured about itself: the hardware and the load time.

`make_variant_run` writes the file next to the run file. The latency report
reads it with `read_variant_measurements`.
"""

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

from secondpass import paths
from secondpass.files import replace_file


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
        return cls(**json.loads(path.read_text())) if path.exists() else None


def detect_chip() -> str | None:
    """The CPU brand string from `sysctl`, or `None` when it cannot be read."""
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def detect_macos() -> str | None:
    """The macOS version, or `None` when this is not macOS."""
    return platform.mac_ver()[0] or None


def read_variant_measurements(subset: str, name: str) -> VariantMeasurements | None:
    """The measurements that were written with a Variant Run, if there are any."""
    return VariantMeasurements.load(paths.measurements_file(subset, name))
