"""The Jev adapter, on saved responses (pytest-recording cassettes).

The cassettes are in `tests/cassettes/test_jev/`. Each one says in a comment whether
it was recorded or built by hand. They hold toy documents, never MS MARCO text.
"""

from pathlib import Path
from typing import Any

import pytest

from secondpass import jev
from secondpass.config import Settings
from secondpass.rerank import CallFailedError, VariantAdapter

QUERY = "what does a reranker do"
DOC_IDS = ["d1", "d2", "d3"]
DOCUMENTS = [
    "BM25 ranks documents by term frequency.",
    "The weather is sunny today.",
    "Rerankers reorder BM25 candidates.",
]


def _without_cookies(response: dict[str, Any]) -> dict[str, Any]:
    """Drop the cookie that the server sets. It has no use in a test."""
    response["headers"].pop("set-cookie", None)
    return response


@pytest.fixture(scope="module")
def vcr_config() -> dict[str, object]:
    # The authorization header carries the opened API key. The body is matched,
    # so that each test checks the settings of the request: the state, the
    # questions, the fixed provider and no fallbacks.
    # The answer body is stored decompressed, so that a reader can see it in git.
    return {
        "filter_headers": ["authorization"],
        "match_on": ["method", "uri", "json_body"],
        "decode_compressed_response": True,
        "before_record_response": _without_cookies,
    }


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> VariantAdapter:
    """The adapter with the owner's key when it is set, so that a recording works."""
    if Settings().openrouter_api_key is None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-value")
    return jev.load()


@pytest.mark.vcr
def test_jev_scores_each_document_in_the_input_order(adapter: VariantAdapter) -> None:
    result = adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert len(result.scores) == len(DOCUMENTS)
    assert result.scores[2] > result.scores[0] > result.scores[1]
    assert result.usage.cost is not None
    assert result.usage.total_tokens is not None


@pytest.mark.vcr
def test_jev_asks_for_a_retry_on_a_rate_limit(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert failure.value.status == "429"
    assert failure.value.retryable
    assert failure.value.retry_after == 3.0


@pytest.mark.vcr
def test_jev_fails_the_call_on_a_refusal(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert failure.value.status == "refusal"
    assert failure.value.retryable
    # The refused answer can be billed, so the usage comes with the failure.
    assert failure.value.usage is not None
    assert failure.value.usage.total_tokens == 487


@pytest.mark.vcr
def test_jev_fails_the_call_when_an_answer_is_missing(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert failure.value.status == "missing-answer"
    assert failure.value.retryable
    assert failure.value.usage is not None


@pytest.mark.vcr
def test_jev_stops_when_another_provider_answers(adapter: VariantAdapter) -> None:
    with pytest.raises(CallFailedError) as failure:
        adapter.score(QUERY, DOC_IDS, DOCUMENTS)

    assert failure.value.status == "wrong-provider"
    assert not failure.value.retryable
    assert failure.value.usage is not None
    assert failure.value.usage.cached_tokens == 0


def test_the_record_holds_the_settings_and_the_input_checksums(tmp_path: Path) -> None:
    first_stage = tmp_path / "first-stage.txt"
    first_stage.write_text("run")
    texts = tmp_path / "texts.jsonl"
    texts.write_text("texts")

    record = jev.run_record(first_stage, texts)

    assert record["model"] == "typesafe/jev-1.14"
    assert record["provider"] == "TypeSafe"
    assert record["allow_fallbacks"] is False
    assert record["timeout_ms"] == 60_000
    assert record["layout"] == "B: one request per query, all candidates in state"
    assert record["question_type"] == "noul"
    assert record["question"] == (
        "Is document `{doc}` relevant to the `query`? Relevant means it answers the "
        "query or contains information that directly addresses it."
    )
    assert record["sdk"] == "openrouter 1.3.285"
    assert isinstance(record["first_stage_run"], str)
    assert isinstance(record["document_texts"], str)
