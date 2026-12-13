import json
from pathlib import Path

import pytest
from vcr import VCR
from vcr.request import Request

from secondpass import paths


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
