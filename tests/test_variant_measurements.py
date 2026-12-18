"""Variant measurements: the file round-trips, and the detection fails softly."""

import subprocess
from pathlib import Path

import pytest

from secondpass import paths, variant_measurements
from secondpass.variant_measurements import (
    VariantMeasurements,
    detect_chip,
    detect_macos,
    read_variant_measurements,
)

MEASURED = VariantMeasurements("Apple M3 Pro", "15.1", "mps", 4.5)


def test_measurements_round_trip_through_a_file(tmp_path: Path) -> None:
    path = tmp_path / "measurements" / "v.json"

    MEASURED.save(path)

    assert VariantMeasurements.load(path) == MEASURED


def test_loading_a_missing_file_gives_none(tmp_path: Path) -> None:
    assert VariantMeasurements.load(tmp_path / "none.json") is None


def test_variant_measurements_are_read_only_from_beside_the_call_log(
    data_in: Path,
) -> None:
    MEASURED.save(paths.measurements_file("development", "v"))

    assert read_variant_measurements("development", "v") is None

    call_log = paths.call_log_file("development", "v")
    MEASURED.save(call_log.with_name("v.measurements.json"))

    assert read_variant_measurements("development", "v") == MEASURED


def test_the_chip_comes_from_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        assert command == ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.CompletedProcess(command, 0, "Apple M3 Pro\n", "")

    monkeypatch.setattr(variant_measurements.subprocess, "run", fake_run)

    assert detect_chip() == "Apple M3 Pro"


def test_the_chip_is_none_when_sysctl_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(variant_measurements.subprocess, "run", fail)

    assert detect_chip() is None


def test_the_chip_is_none_when_sysctl_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hang(
        command: list[str], timeout: float, **_: object
    ) -> subprocess.CompletedProcess[str]:
        assert timeout > 0
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(variant_measurements.subprocess, "run", hang)

    assert detect_chip() is None


def test_the_chip_is_none_when_sysctl_prints_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def empty(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "")

    monkeypatch.setattr(variant_measurements.subprocess, "run", empty)

    assert detect_chip() is None


def test_the_macos_version_is_none_when_the_platform_gives_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        variant_measurements.platform, "mac_ver", lambda: ("", ("", "", ""), "")
    )
    assert detect_macos() is None

    monkeypatch.setattr(
        variant_measurements.platform, "mac_ver", lambda: ("15.1", ("", "", ""), "")
    )
    assert detect_macos() == "15.1"
