from pathlib import Path

from secondpass import paths


def test_every_data_and_result_path_follows_the_test_folder(data_in: Path) -> None:
    redirected = [
        paths.ir_datasets_home(),
        paths.published_run_dir(),
        paths.passages_file("dev", "bge"),
        paths.measurements_file("dev", "bge"),
        paths.index_dir(),
        paths.pyterrier_home(),
        paths.runs_dir("dev"),
        paths.run_file("dev", "bge"),
        paths.scores_file("dev"),
        paths.report_file("dev"),
    ]

    for path in redirected:
        assert path.is_relative_to(data_in), path


def test_run_files_stay_with_the_data_git_ignores(data_in: Path) -> None:
    assert paths.run_file("dev", "bge").is_relative_to(data_in / "local")
