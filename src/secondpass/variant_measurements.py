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
from secondpass.files import replace_file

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
        return cls(**json.loads(path.read_text())) if path.exists() else None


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
    earlier: VariantMeasurements | None = None,
) -> VariantMeasurements:
    """The measurements of a Run: this machine, the device and the load time.

    `torch_device` is the hook of a local Variant, or `None` for any other. Pass
    `earlier` when the Run did not load the Variant. Its device and load time
    are kept, because this Run measured neither; the chip and the macOS version
    are those of this machine. The detectors are looked up when this runs, so a
    test can replace them.
    """
    if earlier is not None:
        torch_device_name, load_seconds = earlier.torch_device, earlier.load_seconds
    else:
        torch_device_name = torch_device() if torch_device else None
    return VariantMeasurements(
        chip=detect_chip(),
        macos=detect_macos(),
        torch_device=torch_device_name,
        load_seconds=load_seconds,
    )


def read_variant_measurements(subset: str, name: str) -> VariantMeasurements | None:
    """The measurements that were written with a Variant Run, if there are any."""
    return VariantMeasurements.load(paths.measurements_file(subset, name))
