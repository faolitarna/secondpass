from pathlib import Path

from secondpass import paths


def test_every_data_and_result_path_follows_the_test_folder(data_in: Path) -> None:
    redirected = [
        paths.ir_datasets_home(),
        paths.published_run_dir(),
        paths.document_texts_file("development", "bge"),
        paths.measurements_file("development", "bge"),
        paths.variant_measurements_file("development", "bge"),
        paths.index_dir(),
        paths.pyterrier_home(),
        paths.runs_dir("development"),
        paths.run_file("development", "bge"),
        paths.scores_file("development"),
        paths.report_file("development"),
    ]

    for path in redirected:
        assert path.is_relative_to(data_in), path


def test_run_files_stay_with_the_data_git_ignores(data_in: Path) -> None:
    assert paths.run_file("development", "bge").is_relative_to(data_in / "local")
