from pathlib import Path

import pytest

from secondpass.shared import paths
from secondpass.shared.subset import (
    draw_subset,
    read_subset,
    subset_queries,
    write_subset,
)


def test_draw_subset_takes_per_year_queries_and_repeats_with_the_same_seed() -> None:
    by_year = {
        "2019": [f"a{number}" for number in range(20)],
        "2020": [f"b{number}" for number in range(20)],
    }

    first = draw_subset(by_year, per_year=5, seed=7)
    second = draw_subset(
        {year: list(reversed(ids)) for year, ids in by_year.items()}, 5, 7
    )

    assert sum(query_id.startswith("a") for query_id in first) == 5
    assert sum(query_id.startswith("b") for query_id in first) == 5
    assert first == second


def test_subset_file_keeps_the_query_ids_and_skips_comment_lines(
    tmp_path: Path,
) -> None:
    path = tmp_path / "development.txt"

    write_subset(path, ["q1", "q2"], header="seed: 7")

    assert path.read_text().startswith("# seed: 7\n")
    assert read_subset(path) == ["q1", "q2"]


def test_all_judged_file_holds_97_queries_and_the_development_subset() -> None:
    all_judged = read_subset(paths.subset_file("all-judged"))

    assert len(set(all_judged)) == len(all_judged) == 97
    assert set(read_subset(paths.subset_file("development"))) <= set(all_judged)


def test_subset_queries_pairs_each_subset_id_with_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from secondpass.shared import trec_dl

    monkeypatch.setattr(paths, "SUBSETS_DIR", tmp_path)
    write_subset(tmp_path / "tiny.txt", ["q2", "q1"], header="test")
    monkeypatch.setattr(
        trec_dl, "queries", lambda: {"q1": "one", "q2": "two", "q3": "three"}
    )

    assert subset_queries("tiny") == {"q2": "two", "q1": "one"}
