from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import override

import pytest
from bs4 import BeautifulSoup
from typer.testing import CliRunner

from secondpass import local_bm25, paths, published_run, trec_dl
from secondpass.cli import app
from secondpass.document_texts import read_document_texts
from secondpass.evaluate import Evaluation
from secondpass.first_stage import LOCAL_RUN_NAME, PUBLISHED_RUN_NAME, Measurements
from secondpass.rerank import CallFailedError, Scores, Usage
from secondpass.runs import Run, ScoredCandidate, read_run, write_run
from secondpass.subset import read_subset
from secondpass.variants import VARIANTS, VariantName

runner = CliRunner()
DEVELOPMENT_SUBSET_FILE = paths.subset_file("development")


@pytest.mark.parametrize(
    ("command", "help_text"),
    [
        ("retrieve", "Run the first stage"),
        ("rerank", "Reorder the candidates"),
        ("evaluate", "Score each run against the qrels and write the HTML report"),
    ],
)
def test_help_lists_each_step_with_its_help_text(command: str, help_text: str) -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert command in result.output
    assert help_text in result.output


def _development_query_ids() -> list[str]:
    return read_subset(DEVELOPMENT_SUBSET_FILE)


class FakeLocalBm25:
    """Stands in for the PyTerrier adapter. It puts the relevant Document second."""

    name = LOCAL_RUN_NAME

    def __init__(self, index_dir: Path, documents: object) -> None:
        pass

    def run_record(
        self, queries: Mapping[str, str], candidate_count: int
    ) -> dict[str, object]:
        return local_bm25.run_record(queries, candidate_count)

    def retrieve(self, queries: Mapping[str, str], candidate_count: int) -> Run:
        return {
            query_id: [ScoredCandidate("other", 2.0), ScoredCandidate("relevant", 1.0)]
            for query_id in queries
        }

    def measurements(self) -> Measurements:
        return Measurements(indexing_seconds=423.0, peak_memory_bytes=3_900_000_000)


@pytest.fixture
def pipeline(data_in: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The pipeline with a fake collection, fake Qrels and a fake local adapter.

    The Published run puts the relevant Document first, so its nDCG@10 is 1.
    Ours puts it second, so its nDCG@10 is 1 / log2(3) = 0.631.
    """
    ids = _development_query_ids()

    def read_published_scores() -> Iterator[tuple[str, str, float]]:
        for query_id in ids:
            yield query_id, "relevant", 2.0
            yield query_id, "other", 1.0

    monkeypatch.setenv("JAVA_HOME", str(data_in))
    monkeypatch.setattr(published_run, "read_published_scores", read_published_scores)
    monkeypatch.setattr(local_bm25, "LocalBm25", FakeLocalBm25)
    monkeypatch.setattr(
        trec_dl,
        "queries",
        lambda: {query_id: f"text of {query_id}" for query_id in ids},
    )
    monkeypatch.setattr(
        trec_dl, "qrels", lambda: [(query_id, "relevant", 3) for query_id in ids]
    )
    monkeypatch.setattr(
        trec_dl,
        "document_texts",
        lambda doc_ids, advance: {doc_id: f"text of {doc_id}" for doc_id in doc_ids},
    )
    return data_in


def test_retrieve_writes_both_runs_and_compares_them(pipeline: Path) -> None:
    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 0, result.output
    for name in (LOCAL_RUN_NAME, PUBLISHED_RUN_NAME):
        assert len(read_run(paths.run_file("development", name))) == 10
        assert set(
            read_document_texts(paths.document_texts_file("development", name))
        ) == {
            "relevant",
            "other",
        }
    assert "0.631" in result.output
    assert "1.000" in result.output
    assert "7 min 3 s" in result.output
    assert "3.90 GB" in result.output


def test_retrieve_stops_with_a_message_without_java(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("JAVA_HOME")

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "JAVA_HOME" in result.output
    assert not paths.run_file("development", LOCAL_RUN_NAME).exists()


def test_retrieve_stops_with_a_message_when_the_published_run_is_malformed(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed() -> Iterator[tuple[str, str, float]]:
        raise published_run.PublishedRunError("run.jsonl:3: 'candidates'")
        yield  # pragma: no cover - makes this function a generator

    monkeypatch.setattr(published_run, "read_published_scores", malformed)

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "run.jsonl:3" in result.output
    assert not paths.run_file("development", PUBLISHED_RUN_NAME).exists()


def test_evaluate_with_bm25_verification_shows_the_difference_of_each_query(
    pipeline: Path,
) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["evaluate", "--bm25-verification"])

    assert result.exit_code == 0, result.output
    for query_id in _development_query_ids():
        assert query_id in result.output
    assert "-0.369" in result.output


def test_evaluate_shows_only_the_means_by_default(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    assert "per query" not in result.output
    assert "-0.369" not in result.output


def test_bm25_verification_stops_without_the_published_run(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])
    paths.run_file("development", PUBLISHED_RUN_NAME).unlink()

    result = runner.invoke(app, ["evaluate", "--bm25-verification"])

    assert result.exit_code == 1
    assert "retrieve" in result.output


VARIANT = VariantName.local_bge
# The fake Variant costs this much for each Call.
CALL_COST = 0.002


class SameScoreVariant:
    """A fake Variant that gives every Candidate the same score."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        self.queries.append(query)
        return Scores([1.0] * len(document_texts), Usage(cost=CALL_COST))


def _use_variant(monkeypatch: pytest.MonkeyPatch, adapter: object) -> None:
    entry = replace(VARIANTS[VARIANT], load=lambda: adapter)
    monkeypatch.setitem(VARIANTS, VARIANT, entry)


@pytest.fixture
def reranker(monkeypatch: pytest.MonkeyPatch) -> SameScoreVariant:
    """The fake Variant in place of the local one."""
    adapter = SameScoreVariant()
    _use_variant(monkeypatch, adapter)
    return adapter


def _variant_folder(variant: VariantName) -> Path:
    return paths.runs_dir("development") / variant / "current"


def _run_file(variant: VariantName, suffix: str) -> Path:
    return next(_variant_folder(variant).glob(f"run-0001-*/run-0001-*{suffix}"))


def _find_only_ours(
    self: FakeLocalBm25, queries: Mapping[str, str], candidate_count: int
) -> Run:
    return {query_id: [ScoredCandidate("only-ours", 1.0)] for query_id in queries}


def test_rerank_reads_the_candidates_of_the_local_run(
    pipeline: Path, reranker: SameScoreVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeLocalBm25, "retrieve", _find_only_ours)
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["rerank"])

    assert result.exit_code == 0, result.output
    reranked = read_run(_run_file(VARIANT, ".run"))
    assert [
        candidate.doc_id for candidate in reranked[_development_query_ids()[0]]
    ] == ["only-ours"]
    assert runner.invoke(app, ["rerank"]).exit_code == 0
    assert runner.invoke(app, ["evaluate"]).exit_code == 0


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_a_reranked_run_of_an_older_first_stage_is_stale(
    pipeline: Path,
    reranker: SameScoreVariant,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    runner.invoke(app, ["retrieve"])
    runner.invoke(app, ["rerank"])
    paths.run_file("development", LOCAL_RUN_NAME).unlink()
    monkeypatch.setattr(FakeLocalBm25, "retrieve", _find_only_ours)
    runner.invoke(app, ["retrieve"])
    old_run_text = _run_file(VARIANT, ".run").read_text()

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert "first_stage_runchanged" in _one_line(result.output)
    assert _run_file(VARIANT, ".run").read_text() == old_run_text
    assert not paths.scores_file("development").exists()


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_a_first_stage_run_with_other_settings_is_stale_for_later_steps(
    pipeline: Path,
    reranker: SameScoreVariant,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    runner.invoke(app, ["retrieve"])
    monkeypatch.setitem(local_bm25.CONTROLS, "c", "0.75")

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert "bwas0.4,now0.75" in _one_line(result.output)


def test_evaluate_stops_at_a_run_file_that_no_command_writes(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])
    write_run(paths.run_file("development", "stray"), {}, tag="stray")

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "stray" in result.output
    assert "Delete" not in result.output


def test_retrieve_says_which_runs_it_keeps(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 0, result.output
    assert f"Kept the existing {LOCAL_RUN_NAME} run" in result.output


def _one_line(output: str) -> str:
    """The output without the line breaks that Rich adds to fit the terminal."""
    return "".join(output.split())


def test_retrieve_stops_when_a_setting_changed(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(app, ["retrieve"])
    path = paths.run_file("development", LOCAL_RUN_NAME)
    before = path.read_text()
    monkeypatch.setitem(local_bm25.CONTROLS, "c", "0.75")

    result = runner.invoke(app, ["retrieve"])

    assert result.exit_code == 1
    assert "bwas0.4,now0.75" in _one_line(result.output)
    assert "Delete" in result.output
    assert path.read_text() == before


def test_evaluate_asks_for_a_missing_first_stage_run_and_keeps_the_reranked_one(
    pipeline: Path, reranker: SameScoreVariant
) -> None:
    runner.invoke(app, ["retrieve"])
    runner.invoke(app, ["rerank"])
    paths.run_file("development", LOCAL_RUN_NAME).unlink()

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "retrieve--subsetdevelopment" in _one_line(result.output)
    assert "Delete" not in result.output


def test_evaluate_asks_for_retrieve_when_the_document_texts_are_missing(
    pipeline: Path, reranker: SameScoreVariant
) -> None:
    runner.invoke(app, ["retrieve"])
    runner.invoke(app, ["rerank"])
    paths.document_texts_file("development", LOCAL_RUN_NAME).unlink()

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert "retrieve--subsetdevelopment" in _one_line(result.output)
    assert "Delete" not in result.output


class StopsAtSecondQuery(SameScoreVariant):
    """A fake Variant whose second Call fails with an error that no retry fixes."""

    @override
    def score(
        self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
    ) -> Scores:
        if len(self.queries) == 1:
            self.queries.append(query)
            raise CallFailedError("402", "Payment required", False, None)
        return super().score(query, doc_ids, document_texts)


def test_a_stopped_rerank_shows_the_error_and_how_to_resume(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(app, ["retrieve"])
    _use_variant(monkeypatch, StopsAtSecondQuery())

    result = runner.invoke(app, ["rerank"])

    assert result.exit_code == 1
    assert "Payment required" in result.output
    assert "keepsthefinishedqueries" in _one_line(result.output)
    assert "rerank--subsetdevelopment--variant" in _one_line(result.output)
    assert not list(_variant_folder(VARIANT).glob("*/*.run"))


def test_a_call_log_of_other_settings_is_stale(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.invoke(app, ["retrieve"])
    _use_variant(monkeypatch, StopsAtSecondQuery())
    runner.invoke(app, ["rerank"])
    entry = VARIANTS[VARIANT]
    changed = replace(entry, record=lambda *inputs: {"model": "other"})
    monkeypatch.setitem(VARIANTS, VARIANT, changed)

    result = runner.invoke(app, ["rerank", "--runs", "3"])

    assert result.exit_code == 1
    assert "calls.jsonl" in _one_line(result.output)
    assert "--runs3" in _one_line(result.output)


def test_evaluate_writes_the_report_and_prints_its_link(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    report = paths.report_file("development")
    assert report.exists()
    assert report.as_uri() in _one_line(result.output)
    interactive = paths.LOCAL_DIR / "reports/development/report.html"
    assert interactive.is_file()
    assert interactive.as_uri() in _one_line(result.output)


def _report_rows(section: str) -> list[list[str]]:
    html = paths.report_file("development").read_text()
    return [
        [cell.get_text(" ", strip=True) for cell in row.select("th, td")]
        for row in BeautifulSoup(html, "html.parser").select(
            f"#{section} tbody tr:has(td)"
        )
    ]


def test_report_shows_the_cost_of_each_variant_run(
    pipeline: Path, reranker: SameScoreVariant
) -> None:
    for command in ("retrieve", "rerank", "evaluate"):
        assert runner.invoke(app, [command]).exit_code == 0

    quality = [row[:4] for row in _report_rows("quality")]
    assert ["BGE reranker", "1", "0.631", "$0.0200"] in quality
    assert ["Local BM25", "1", "0.631", "-"] in quality


def test_evaluate_prints_and_reports_the_latency_of_each_variant_run(
    pipeline: Path, reranker: SameScoreVariant
) -> None:
    for command in ("retrieve", "rerank"):
        assert runner.invoke(app, [command]).exit_code == 0

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    output = _one_line(result.output)
    assert "Latency,developmentsubset" in output
    assert "Onlythesuccessfulattemptofa" in output
    html = paths.report_file("development").read_text()
    assert _report_rows("latency")[0][:2] == ["BGE reranker · run 1", "9"]
    assert "Only the successful attempt of a Query counts" in html


def test_evaluate_shows_no_latency_table_without_variant_runs(pipeline: Path) -> None:
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    assert "Latency" not in result.output
    assert "Latency" not in paths.report_file("development").read_text()


def test_the_cohere_variant_stops_without_an_api_key(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from secondpass import cohere
    from secondpass.config import Settings

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(cohere, "Settings", lambda: Settings(_env_file=None))
    runner.invoke(app, ["retrieve"])

    result = runner.invoke(app, ["rerank", "--variant", VariantName.openrouter_cohere])

    assert result.exit_code == 1
    assert "OPENROUTER_API_KEY" in result.output


def test_evaluate_reports_the_runs_of_every_variant(
    pipeline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner.invoke(app, ["retrieve"]).exit_code == 0
    for name, variant in VARIANTS.items():
        monkeypatch.setitem(VARIANTS, name, replace(variant, load=SameScoreVariant))
        result = runner.invoke(app, ["rerank", "--variant", name])
        assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 0, result.output
    latency_names = [row[0] for row in _report_rows("latency")]
    assert latency_names == [
        "BGE reranker · run 1",
        "Cohere · run 1",
        "Jev · run 1",
    ]


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_bad_call_log_stops_command_with_file_and_line(
    pipeline: Path, reranker: SameScoreVariant, command: str
) -> None:
    assert runner.invoke(app, ["retrieve"]).exit_code == 0
    assert runner.invoke(app, ["rerank"]).exit_code == 0
    if command == "rerank":
        _run_file(VARIANT, ".run").unlink()
    log = _run_file(VARIANT, ".calls.jsonl")
    log.write_text("{")

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert log.name in _one_line(result.output)
    assert "line1" in _one_line(result.output)
    assert not paths.scores_file("development").exists()


def test_rerank_runs_resume_and_evaluate_the_current_set(
    pipeline: Path, reranker: SameScoreVariant
) -> None:
    assert runner.invoke(app, ["retrieve"]).exit_code == 0
    assert runner.invoke(app, ["rerank"]).exit_code == 0
    assert len(reranker.queries) == 10
    command = ["rerank", "--runs", "3"]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert len(reranker.queries) == 30
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert len(reranker.queries) == 30

    result = runner.invoke(app, ["evaluate"])
    assert result.exit_code == 0, result.output
    assert ["BGE reranker", "3", "0.631"] in [
        row[:3] for row in _report_rows("quality")
    ]
    assert _report_rows("comparisons")[0][-4:] == ["0", "10", "0", "—"]

    removed = next(_variant_folder(VARIANT).glob("run-0002-*"))
    removed.rename(pipeline / "removed-run")
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert len(reranker.queries) == 40
    assert runner.invoke(app, ["evaluate"]).exit_code == 0
    details = Evaluation.load(paths.scores_file("development")).run_details
    assert [run.run_number for run in details.values()] == [1, 2, 3]
    assert removed.name not in details

    _variant_folder(VARIANT).rename(pipeline / "archived-set")
    result = runner.invoke(app, ["evaluate"])
    assert result.exit_code == 0, result.output
    assert VARIANT not in paths.report_file("development").read_text()


def test_rerank_resumes_the_interrupted_run_and_skips_the_completed_one(
    pipeline: Path, reranker: SameScoreVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner.invoke(app, ["retrieve"]).exit_code == 0
    assert runner.invoke(app, ["rerank", "--runs", "1"]).exit_code == 0
    stopped = StopsAtSecondQuery()
    _use_variant(monkeypatch, stopped)
    command = ["rerank", "--runs", "3"]
    result = runner.invoke(app, command)
    assert result.exit_code == 1, result.output
    assert "--runs3" in _one_line(result.output)
    assert len(stopped.queries) == 2

    result = runner.invoke(app, ["evaluate"])
    assert result.exit_code == 0, result.output
    assert ["BGE reranker", "1", "0.631"] in [
        row[:3] for row in _report_rows("quality")
    ]

    _use_variant(monkeypatch, reranker)
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert len(reranker.queries) == 29
    assert reranker.queries.count(stopped.queries[0]) == 2


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_a_regular_file_in_place_of_the_current_folder_stops_the_command(
    pipeline: Path, command: str
) -> None:
    assert runner.invoke(app, ["retrieve"]).exit_code == 0
    folder = _variant_folder(VARIANT)
    folder.parent.mkdir()
    folder.touch()

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert "mustbeadirectory" in _one_line(result.output)
    assert str(folder) in _one_line(result.output)


@pytest.mark.parametrize("command", ["rerank", "evaluate"])
def test_a_file_of_the_old_single_run_layout_stops_the_command(
    pipeline: Path, command: str
) -> None:
    assert runner.invoke(app, ["retrieve"]).exit_code == 0
    old_file = paths.runs_dir("development") / f"{VARIANT}.calls.jsonl"
    old_file.write_text("")

    result = runner.invoke(app, [command])

    assert result.exit_code == 1
    assert "oldsingle-Runlayout" in _one_line(result.output)
    assert old_file.name in _one_line(result.output)


@pytest.mark.parametrize("subset", ["development", "all-judged"])
def test_quality_and_examples_match_without_exporting_text(
    pipeline: Path,
    subset: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RelevantFirst:
        def score(
            self, query: str, doc_ids: Sequence[str], document_texts: Sequence[str]
        ) -> Scores:
            return Scores(
                [float(doc == "relevant") for doc in doc_ids], Usage(cost=CALL_COST)
            )

    _use_variant(monkeypatch, RelevantFirst())
    development = paths.subset_file("development")
    monkeypatch.setattr(paths, "subset_file", lambda name: development)
    for command in ("retrieve", "rerank", "evaluate"):
        result = runner.invoke(app, [command, "--subset", subset])
        assert result.exit_code == 0, result.output
    html = paths.report_file(subset).read_text()
    scores = paths.scores_file(subset).read_text()
    for value in (
        "Judged@10",
        "Recall@100",
        "Oracle nDCG@10",
        "+0.369",
        "100.0%",
        "Largest improvement",
        "No qualifying example",
        "relevant",
    ):
        assert value in html and value in result.output
    assert "text of relevant" in result.output
    assert f"text of {min(_development_query_ids())}" in result.output
    interactive = paths.interactive_report_file(subset).read_text()
    assert "text of " not in html + scores + interactive
    assert "<script" not in html
    assert "data:font/woff2" in html and "data:font/woff2" in interactive
    assert "vegaEmbed" in interactive and "chart-specs" in interactive
    assert "+0.369" in interactive
    assert runner.invoke(app, ["evaluate", "--subset", subset]).exit_code == 0
    assert paths.report_file(subset).read_text() == html


def test_evaluate_rejects_a_variant_that_changed_the_candidates(
    pipeline: Path, reranker: SameScoreVariant
) -> None:
    for command in ("retrieve", "rerank"):
        assert runner.invoke(app, [command]).exit_code == 0
    run = _run_file(VARIANT, ".run")
    query_id = run.read_text().split()[0]
    run.write_text(run.read_text().replace(" other ", " different ", 1))

    result = runner.invoke(app, ["evaluate"])

    assert result.exit_code == 1
    assert query_id in result.output and run.stem in _one_line(result.output)
    assert not paths.scores_file("development").exists()
