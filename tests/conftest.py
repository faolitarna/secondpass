from pathlib import Path

import pytest

from secondpass import paths


@pytest.fixture
def data_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send every data and result path of the pipeline to `tmp_path`."""
    monkeypatch.setattr(paths, "LOCAL_DIR", tmp_path / "local")
    monkeypatch.setattr(paths, "RESULTS_DIR", tmp_path / "results")
    return tmp_path
