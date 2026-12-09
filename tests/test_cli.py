import pytest
from typer.testing import CliRunner

from secondpass.cli import app

runner = CliRunner()


@pytest.mark.parametrize(
    ("command", "help_text"),
    [
        ("retrieve", "Run the first stage"),
        ("rerank", "Reorder the candidates"),
        ("evaluate", "Score each run"),
        ("report", "Write the HTML report"),
    ],
)
def test_help_lists_each_step_with_its_help_text(command: str, help_text: str) -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert command in result.output
    assert help_text in result.output


@pytest.mark.parametrize("command", ["retrieve", "rerank", "evaluate", "report"])
def test_unbuilt_step_fails_and_names_its_issue(command: str) -> None:
    result = runner.invoke(app, [command])

    assert result.exit_code != 0
    assert "This step is not built yet, see #9." in result.output
