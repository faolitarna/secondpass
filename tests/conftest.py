import json
from pathlib import Path
from typing import Any

import pytest
from vcr import VCR
from vcr.request import Request

from secondpass.report.latency import Latency, LatencyRow
from secondpass.shared import paths
from secondpass.variants.measurements import VariantMeasurements


@pytest.fixture
def local_latency_row() -> LatencyRow:
    return LatencyRow(
        run_name="local-bge",
        latency=Latency(
            query_count=99,
            p50=1.234,
            p95=2.5,
            cold_start_seconds=7.0,
            retries=3,
            first_started_at="2026-12-18T11:00:00.123456+01:00",
            last_started_at="2026-12-18T10:09:30+00:00",
        ),
        measurements=VariantMeasurements(
            chip="Apple M2 Pro", macos="26.1", torch_device="mps", load_seconds=4.5
        ),
    )


@pytest.fixture
def data_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send every data and result path of the pipeline to `tmp_path`."""
    monkeypatch.setattr(paths, "LOCAL_DIR", tmp_path / "local")
    monkeypatch.setattr(paths, "RESULTS_DIR", tmp_path / "results")
    return tmp_path


def _same_json_body(recorded: Request, sent: Request) -> None:
    """Match the request bodies as JSON, so that the order of keys does not count."""
    if json.loads(recorded.body or "null") != json.loads(sent.body or "null"):
        raise AssertionError(f"The request body differs: {sent.body!r}")


def pytest_recording_configure(config: pytest.Config, vcr: VCR) -> None:
    vcr.register_matcher("json_body", _same_json_body)


def _without_cookies(response: dict[str, Any]) -> dict[str, Any]:
    """Drop the cookie that the server sets. It has no use in a test."""
    response["headers"].pop("set-cookie", None)
    return response


@pytest.fixture(scope="module")
def vcr_config() -> dict[str, object]:
    """The cassette settings of the OpenRouter adapters.

    The authorization header carries the opened API key, so it is filtered out. The
    body is matched, so that each test checks the settings of the request, such as
    the fixed provider and no fallbacks. The answer body is stored decompressed, so
    that a reader can see it in git.
    """
    return {
        "filter_headers": ["authorization"],
        "match_on": ["method", "uri", "json_body"],
        "decode_compressed_response": True,
        "before_record_response": _without_cookies,
    }
