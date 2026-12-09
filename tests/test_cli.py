import pytest
from typer.testing import CliRunner

from secondpass.cli import app

runner = CliRunner()


def test_help_lists_each_step_with_its_help_text() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "retrieve" in result.output
    assert "Run the first stage" in result.output
    assert "rerank" in result.output
    assert "Reorder the candidates" in result.output
    assert "evaluate" in result.output
    assert "Score each run" in result.output
    assert "report" in result.output
    assert "Write the HTML report" in result.output


@pytest.mark.parametrize("command", ["retrieve", "rerank", "evaluate", "report"])
def test_unbuilt_step_fails_and_names_its_issue(command: str) -> None:
    result = runner.invoke(app, [command])

    assert result.exit_code != 0
    assert "This step is not built yet, see #9." in result.output
